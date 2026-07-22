# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Dataset + model-response loading for the public GAMUT evaluator.

The **dataset** provides the ground-truth rubric for each example. It can be:
  * a HuggingFace dataset name (e.g. ``"facebook/GAMUT"``), optionally with
    a split, loaded via ``datasets.load_dataset``; or
  * a local ``.jsonl`` / ``.csv`` file with the same columns.

Required dataset columns (aliases tolerated):
  * ``id``        (aliases: ``session_id``) — unique example id
  * ``question``  (aliases: ``prompt``, ``query``)
  * ``rubrics``   (aliases: ``rubric``) — the rubric JSON (string or object)

The **responses** file is a local JSONL produced by whatever system you are
evaluating. One object per line:
  * ``id``      — must match a dataset ``id``
  * ``response``(aliases: ``answer``, ``model_answer``, ``output``, ``prediction``)

See the README for the full format spec.
"""

from __future__ import annotations

import csv
import json
from typing import Any, Dict, Iterable, List, Optional

_ID_KEYS = ("id", "session_id", "example_id", "qid")
_QUESTION_KEYS = ("question", "prompt", "query")
_RUBRIC_KEYS = ("rubrics", "rubric")
_RESPONSE_KEYS = ("response", "answer", "model_answer", "output", "prediction")


def _first(row: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] not in (None, ""):
            return row[k]
    return default


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _read_csv(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def load_dataset_examples(
    dataset: str,
    split: Optional[str] = None,
    hf_config: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load ground-truth examples from HuggingFace or a local file.

    Returns rows normalized to ``{id, question, rubrics}`` **in file order,
    preserving duplicates** so the caller can detect duplicate ids rather than
    silently collapsing them.
    """
    if dataset.endswith(".jsonl"):
        raw = _read_jsonl(dataset)
    elif dataset.endswith(".csv"):
        raw = _read_csv(dataset)
    else:
        # Treat as a HuggingFace dataset name.
        from datasets import load_dataset as hf_load  # lazy import

        ds = hf_load(dataset, hf_config, split=split or "test")
        raw = [dict(r) for r in ds]

    examples: List[Dict[str, Any]] = []
    for i, row in enumerate(raw):
        examples.append({
            "id": str(_first(row, _ID_KEYS, f"row_{i}")),
            "question": _first(row, _QUESTION_KEYS, ""),
            "rubrics": _first(row, _RUBRIC_KEYS, ""),
        })
        if limit is not None and len(examples) >= limit:
            break
    return examples


def load_response_rows(path: str) -> List[Dict[str, Any]]:
    """Load model-response rows normalized to ``{id, response}``, in file
    order, **preserving duplicate ids** so they can be detected downstream."""
    if path.endswith(".csv"):
        raw = _read_csv(path)
    else:
        raw = _read_jsonl(path)
    rows: List[Dict[str, Any]] = []
    for i, row in enumerate(raw):
        rows.append({
            "id": str(_first(row, _ID_KEYS, f"row_{i}")),
            "response": _first(row, _RESPONSE_KEYS, "") or "",
        })
    return rows


def load_responses(path: str) -> Dict[str, str]:
    """Load a model-response JSONL/CSV into ``{id: response_text}``.

    Convenience map; collapses duplicate ids (last wins). Use
    ``load_response_rows`` when you need to detect duplicates.
    """
    return {r["id"]: r["response"] for r in load_response_rows(path)}
