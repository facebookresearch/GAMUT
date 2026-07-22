#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Download GAMUT images from CRAG-MM.

The GAMUT dataset (released on the HF Hub) ships only ``session_id``,
``question``, and ``rubrics`` — it does NOT contain images. The images live in
the CRAG-MM dataset (``crag-mm-2025/crag-mm-single-turn-public``). This script
joins the two on ``session_id`` and materializes one image file per example so
you can run multimodal evaluation locally.

CRAG-MM stores an image in one of two ways per example:
  * ``image``     — a built-in image embedded in the dataset (preferred), or
  * ``image_url`` — a URL to fetch when no built-in image is present.

For each GAMUT example we save the built-in ``image`` if present; otherwise we
download ``image_url``. Output is ``{session_id}.png`` in the images folder,
plus a JSONL that adds an ``image_path`` field to every example.

URLs rot over time, so some ``image_url`` downloads WILL eventually fail. That
is expected and NON-fatal: the script keeps going, writes a row only for
examples whose image was obtained, and prints a loud, explicit summary of any
misses at the end (also written to ``missing_images.txt``).

Dependencies (install with pip):
    datasets   # to load GAMUT + CRAG-MM from the HF Hub
    pillow     # to save images as PNG
    requests   # to fetch image_url

Usage:
    python download_images.py --output-dir ./gamut_data
    python download_images.py --output-dir ./gamut_data \\
        --gamut-dataset facebook/GAMUT --crag-splits validation public_test
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Third-party deps (datasets, pillow, requests) are imported lazily inside the
# functions that need them, via _require_deps(). This keeps `--help` and arg
# parsing working even when the deps aren't installed yet.


def _require_deps():
    """Import the heavy third-party deps, with friendly errors if missing."""
    missing = []
    try:
        from datasets import load_dataset  # type: ignore  # noqa: F401
    except ImportError:
        missing.append("datasets")
    try:
        from PIL import Image  # type: ignore  # noqa: F401
    except ImportError:
        missing.append("pillow")
    try:
        import requests  # type: ignore  # noqa: F401
    except ImportError:
        missing.append("requests")
    if missing:
        sys.exit("ERROR: missing required package(s): " + ", ".join(missing) +
                 "\n  Install with: pip install " + " ".join(missing) +
                 "\n  (or: pip install -r requirements.txt)")


DEFAULT_GAMUT = "facebook/GAMUT"
CRAG = "crag-mm-2025/crag-mm-single-turn-public"
CRAG_CONFIG = "default"
DEFAULT_CRAG_SPLITS = ["validation", "public_test"]

# ID field aliases in the GAMUT dataset (join key to CRAG-MM's session_id).
_ID_KEYS = ("session_id", "image_id", "id")
_QUESTION_KEYS = ("question", "prompt", "query")
_RUBRIC_KEYS = ("rubrics", "rubric")

REQUEST_TIMEOUT = 30
REQUEST_RETRIES = 3
USER_AGENT = "gamut-image-downloader/1.0"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _first(row: Dict[str, Any], keys, default=None):
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return default


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_gamut(dataset: str, split: Optional[str]) -> List[Dict[str, Any]]:
    """Load GAMUT examples normalized to {session_id, question, rubrics}."""
    if dataset.endswith(".jsonl"):
        rows = [json.loads(l) for l in open(dataset, encoding="utf-8") if l.strip()]
    else:
        from datasets import load_dataset  # type: ignore
        ds = load_dataset(dataset, split=split or "test")
        rows = [dict(r) for r in ds]
    out = []
    for i, r in enumerate(rows):
        out.append({
            "session_id": str(_first(r, _ID_KEYS, f"row_{i}")),
            "question": _first(r, _QUESTION_KEYS, ""),
            "rubrics": _first(r, _RUBRIC_KEYS, ""),
        })
    return out


def build_crag_index(splits: List[str]):
    """Index CRAG-MM by session_id.

    Returns ``(index, datasets)`` where ``index`` maps
    ``session_id -> (split, row_position)`` and ``datasets`` maps
    ``split -> Dataset``. We store positions (not the images themselves) so we
    don't hold thousands of decoded images in memory; the row — and thus its
    built-in image — is fetched lazily only when that example is processed.
    """
    index: Dict[str, Tuple[str, int]] = {}
    datasets: Dict[str, Any] = {}
    from datasets import load_dataset  # type: ignore
    for split in splits:
        _log(f"[crag] loading split '{split}' ...")
        ds = load_dataset(CRAG, CRAG_CONFIG, split=split)
        datasets[split] = ds
        sids = ds["session_id"]  # single columnar read, no image decode
        added = 0
        for pos, sid in enumerate(sids):
            if sid is not None and sid not in index:
                index[sid] = (split, pos)
                added += 1
        _log(f"[crag] '{split}': {len(ds)} rows (+{added} new; index now {len(index)})")
    return index, datasets


# ---------------------------------------------------------------------------
# Image acquisition
# ---------------------------------------------------------------------------

def save_pil_png(img, path: str) -> None:
    if img.mode not in ("RGB", "RGBA", "L"):
        img = img.convert("RGB")
    img.save(path, format="PNG")


def download_url_png(url: str, path: str) -> None:
    """Fetch an image URL and save as PNG. Raises on failure."""
    import requests  # type: ignore
    from PIL import Image  # type: ignore
    headers = {"User-Agent": USER_AGENT}
    last_exc: Optional[Exception] = None
    for attempt in range(REQUEST_RETRIES):
        try:
            resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content))
            img.load()
            save_pil_png(img, path)
            return
        except Exception as e:  # noqa: BLE001
            last_exc = e
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"failed to download/parse image url: {last_exc}")


def acquire_image(
    session_id: str,
    locator: Optional[Tuple[str, int]],
    datasets: Dict[str, Any],
    images_dir: str,
) -> Tuple[Optional[str], str]:
    """Return (relative_image_path or None, source_tag).

    ``locator`` is ``(split, row_position)`` into ``datasets``, or None if the
    session_id has no CRAG-MM match. source_tag ∈ {builtin, url, MISSING:...}.
    """
    fname = f"{session_id}.png"
    fpath = os.path.join(images_dir, fname)

    if locator is None:
        return None, "MISSING:no_crag_match"

    split, pos = locator
    try:
        row = datasets[split][pos]  # decodes the built-in image lazily
    except Exception as e:  # noqa: BLE001
        return None, f"MISSING:crag_row_read_failed:{type(e).__name__}"

    img = row.get("image")
    if img is not None:
        try:
            save_pil_png(img, fpath)
            return fname, "builtin"
        except Exception as e:  # noqa: BLE001
            return None, f"MISSING:builtin_save_failed:{type(e).__name__}"

    url = row.get("image_url") or ""
    if url:
        try:
            download_url_png(url, fpath)
            return fname, "url"
        except Exception as e:  # noqa: BLE001
            return None, f"MISSING:url_failed:{type(e).__name__}"

    return None, "MISSING:no_image_and_no_url"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download GAMUT images from CRAG-MM and emit a JSONL with "
                    "image_path.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-dir", required=True,
                   help="Output dir. Creates <dir>/images/ and <dir>/gamut_with_images.jsonl.")
    p.add_argument("--gamut-dataset", default=DEFAULT_GAMUT,
                   help="GAMUT HF dataset name, or a local .jsonl path.")
    p.add_argument("--gamut-split", default="test",
                   help="GAMUT split (HF datasets only).")
    p.add_argument("--crag-splits", nargs="+", default=DEFAULT_CRAG_SPLITS,
                   help="CRAG-MM splits to index for image lookup.")
    p.add_argument("--limit", type=int, default=None,
                   help="Only process the first N examples (debugging).")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    _require_deps()
    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    jsonl_path = os.path.join(args.output_dir, "gamut_with_images.jsonl")
    missing_path = os.path.join(args.output_dir, "missing_images.txt")

    _log(f"Loading GAMUT dataset: {args.gamut_dataset}")
    gamut = load_gamut(args.gamut_dataset, args.gamut_split)
    if args.limit:
        gamut = gamut[: args.limit]
    _log(f"  {len(gamut)} GAMUT examples")

    crag_index, crag_datasets = build_crag_index(args.crag_splits)

    n_total = len(gamut)
    n_builtin = 0
    n_url = 0
    missing: List[Tuple[str, str]] = []

    with open(jsonl_path, "w", encoding="utf-8") as out:
        for i, ex in enumerate(gamut):
            sid = ex["session_id"]
            rel_path, src = acquire_image(
                sid, crag_index.get(sid), crag_datasets, images_dir)
            if rel_path is None:
                missing.append((sid, src))
            else:
                if src == "builtin":
                    n_builtin += 1
                elif src == "url":
                    n_url += 1
                rec = {
                    "session_id": sid,
                    "question": ex["question"],
                    "rubrics": ex["rubrics"],
                    "image_path": os.path.join("images", rel_path),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (i + 1) % 100 == 0 or (i + 1) == n_total:
                _log(f"  processed {i + 1}/{n_total} "
                     f"(builtin={n_builtin}, url={n_url}, missing={len(missing)})")

    n_ok = n_builtin + n_url

    # Missing report.
    if missing:
        with open(missing_path, "w", encoding="utf-8") as f:
            for sid, reason in missing:
                f.write(f"{sid}\t{reason}\n")

    # ---- loud, explicit summary ----
    _log("")
    _log("=" * 64)
    _log("GAMUT IMAGE DOWNLOAD SUMMARY")
    _log("=" * 64)
    _log(f"  GAMUT examples          : {n_total}")
    _log(f"  images downloaded (OK)  : {n_ok}  (builtin={n_builtin}, url={n_url})")
    _log(f"  JSONL rows written      : {n_ok}")
    _log(f"  MISSING images          : {len(missing)}")
    if n_ok == n_total and not missing:
        _log("  STATUS                  : COMPLETE — every example has an image ✓")
    else:
        _log("  " + "!" * 60)
        _log(f"  STATUS                  : INCOMPLETE — {len(missing)} image(s) "
             f"could not be obtained.")
        _log(f"  The JSONL contains {n_ok} rows, NOT the full {n_total}.")
        _log(f"  Missing session_ids + reasons -> {missing_path}")
        # break down reasons
        by_reason: Dict[str, int] = {}
        for _sid, reason in missing:
            key = reason.split(":", 2)
            key = ":".join(key[:2]) if len(key) > 1 else reason
            by_reason[key] = by_reason.get(key, 0) + 1
        for reason, n in sorted(by_reason.items(), key=lambda kv: -kv[1]):
            _log(f"      {reason}: {n}")
        _log("  (This is expected over time as some image URLs become invalid.)")
        _log("  " + "!" * 60)
    _log("=" * 64)
    _log(f"  images dir  -> {images_dir}")
    _log(f"  jsonl       -> {jsonl_path}")

    # Non-fatal: exit 0 even with missing images (URL rot is expected). Callers
    # that require full coverage can check the summary / missing_images.txt.
    return 0


if __name__ == "__main__":
    sys.exit(main())
