# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end test: mock inference + mock judge, verifying ZERO silent drops.

Runs evaluate.py as a subprocess against a mock OpenAI-compatible server and
asserts the coverage/integrity gate behaves correctly in every scenario:

  A. Clean run           -> full_coverage=True, exit 0, metric over ALL examples
  B. Missing response    -> gate FAILS (exit 2), reports missing_response
  C. Duplicate resp id   -> gate FAILS, reports duplicate_response_id
  D. Truncated judge     -> gate FAILS, reports judge_error (finish_reason=length)
  E. Dropped verdict     -> gate FAILS, reports judge_error (verdict count mismatch)
  F. --allow-partial     -> exit 0 but full_coverage=False + n_problems>0

Run:  python tests/e2e_test.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from http.server import HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PORT = 8899
BASE_URL = f"http://127.0.0.1:{PORT}/v1"


def _rubric(handle_prefix=""):
    """A 4-element rubric across all 3 tiers; handle_prefix injects a mode marker."""
    return {
        "Question": "q",
        "Answer Critical": [
            {"Handle": f"{handle_prefix}Species", "Ingredient": "id species", "Specifics": []},
            {"Handle": "MatureHeight", "Ingredient": "height", "Specifics": []},
        ],
        "Valuable": [{"Handle": "Range", "Ingredient": "range", "Specifics": []}],
        "Context": [{"Handle": "Longevity", "Ingredient": "longevity", "Specifics": []}],
    }


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def mock_inference(dataset_rows, drop_ids=(), dup_ids=()):
    """Simulate an inference step: produce a response per dataset example.

    drop_ids: ids to OMIT (missing response).
    dup_ids:  ids to EMIT TWICE (duplicate response id).
    """
    out = []
    for row in dataset_rows:
        rid = row["id"]
        if rid in drop_ids:
            continue
        out.append({"id": rid, "response": f"answer for {rid}"})
        if rid in dup_ids:
            out.append({"id": rid, "response": f"answer for {rid} (dup)"})
    return out


def run_eval(dataset_path, responses_path, out_dir, allow_partial=False):
    cmd = [
        sys.executable, os.path.join(ROOT, "evaluate.py"),
        "--dataset", dataset_path,
        "--responses", responses_path,
        "--judge-model", "mock-judge",
        "--base-url", BASE_URL,
        "--output-dir", out_dir,
        "--concurrency", "4",
        "--max-retries", "2",
        "--max-tokens", "2048",
    ]
    if allow_partial:
        cmd.append("--allow-partial")
    env = dict(os.environ, OPENAI_API_KEY="sk-mock", PYTHONPATH=ROOT)
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return p


def load_json(path):
    with open(path) as f:
        return json.load(f)


def problem_kinds(out_dir):
    rep = load_json(os.path.join(out_dir, "validation_report.json"))
    return sorted({p["kind"] for p in rep["problems"]}), rep


def main():
    # Start mock server
    sys.path.insert(0, HERE)
    from mock_openai_server import Handler
    srv = HTTPServer(("127.0.0.1", PORT), Handler)
    import threading
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    time.sleep(0.3)

    tmp = tempfile.mkdtemp(prefix="gamut_e2e_")
    failures = []

    def check(name, cond, detail=""):
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}" + (f" -- {detail}" if detail and not cond else ""))
        if not cond:
            failures.append(name)

    try:
        # ---- Scenario A: clean full-coverage run ----
        print("A. Clean run (all responses present, judge healthy)")
        ds = [{"id": f"ex_{i:03d}", "question": "q", "rubrics": json.dumps(_rubric())}
              for i in range(6)]
        dpath = os.path.join(tmp, "ds_clean.jsonl"); _write_jsonl(dpath, ds)
        rpath = os.path.join(tmp, "resp_clean.jsonl")
        _write_jsonl(rpath, mock_inference(ds))
        od = os.path.join(tmp, "out_A")
        p = run_eval(dpath, rpath, od)
        check("A exit 0", p.returncode == 0, f"rc={p.returncode}\n{p.stdout[-500:]}")
        if os.path.exists(os.path.join(od, "summary.json")):
            s = load_json(os.path.join(od, "summary.json"))
            check("A full_coverage True", s.get("full_coverage") is True, str(s))
            check("A n_scored==6", s.get("n_scored") == 6, str(s))
            check("A n_expected==6", s.get("n_expected") == 6)
            check("A final_score==1.0", abs(s.get("final_score", -9) - 1.0) < 1e-9, str(s))
            # raw file has exactly 6 records
            raw = [l for l in open(os.path.join(od, "per_example_results.jsonl"))]
            check("A raw has 6 records", len(raw) == 6, f"got {len(raw)}")

        # ---- Scenario B: a missing response ----
        print("B. Missing response (inference dropped ex_002)")
        rpath = os.path.join(tmp, "resp_missing.jsonl")
        _write_jsonl(rpath, mock_inference(ds, drop_ids={"ex_002"}))
        od = os.path.join(tmp, "out_B")
        p = run_eval(dpath, rpath, od)
        check("B exit 2 (gate fails)", p.returncode == 2, f"rc={p.returncode}")
        kinds, rep = problem_kinds(od)
        check("B flags missing_response", "missing_response" in kinds, str(kinds))
        check("B no summary.json (metric withheld)",
              not os.path.exists(os.path.join(od, "summary.json")))

        # ---- Scenario C: duplicate response id ----
        print("C. Duplicate response id (ex_003 emitted twice)")
        rpath = os.path.join(tmp, "resp_dup.jsonl")
        _write_jsonl(rpath, mock_inference(ds, dup_ids={"ex_003"}))
        od = os.path.join(tmp, "out_C")
        p = run_eval(dpath, rpath, od)
        check("C exit 2", p.returncode == 2, f"rc={p.returncode}")
        kinds, rep = problem_kinds(od)
        check("C flags duplicate_response_id", "duplicate_response_id" in kinds, str(kinds))

        # ---- Scenario D: truncated judge output (max_tokens) ----
        print("D. Judge truncation (finish_reason=length) on one example")
        ds_trunc = list(ds)
        ds_trunc[1] = {"id": "ex_001", "question": "q",
                       "rubrics": json.dumps(_rubric(handle_prefix="TRUNCATE_"))}
        dpath_d = os.path.join(tmp, "ds_trunc.jsonl"); _write_jsonl(dpath_d, ds_trunc)
        rpath_d = os.path.join(tmp, "resp_trunc.jsonl")
        _write_jsonl(rpath_d, mock_inference(ds_trunc))
        od = os.path.join(tmp, "out_D")
        p = run_eval(dpath_d, rpath_d, od)
        check("D exit 2", p.returncode == 2, f"rc={p.returncode}")
        kinds, rep = problem_kinds(od)
        check("D flags judge_error (truncation)", "judge_error" in kinds, str(kinds))
        # confirm the truncation reason is captured, not silently dropped
        det = " ".join(p["detail"] for p in rep["problems"])
        check("D truncation reason surfaced", "length" in det or "truncat" in det, det[:200])

        # ---- Scenario E: dropped verdict (too few) ----
        print("E. Judge drops a verdict (fewer than rubric elements)")
        ds_drop = list(ds)
        ds_drop[2] = {"id": "ex_002", "question": "q",
                      "rubrics": json.dumps(_rubric(handle_prefix="DROP_ONE_"))}
        dpath_e = os.path.join(tmp, "ds_drop.jsonl"); _write_jsonl(dpath_e, ds_drop)
        rpath_e = os.path.join(tmp, "resp_drop.jsonl")
        _write_jsonl(rpath_e, mock_inference(ds_drop))
        od = os.path.join(tmp, "out_E")
        p = run_eval(dpath_e, rpath_e, od)
        check("E exit 2", p.returncode == 2, f"rc={p.returncode}")
        kinds, rep = problem_kinds(od)
        # judge client should reject it (count mismatch) -> judge_error, or the
        # validation gate flags the per-tier verdict-count mismatch.
        check("E flags a problem", ("judge_error" in kinds) or
              ("verdict_count_mismatch" in kinds) or
              ("total_verdict_mismatch" in kinds), str(kinds))

        # ---- Scenario F: --allow-partial override ----
        print("F. --allow-partial reports a PARTIAL metric (exit 0, full_coverage False)")
        rpath = os.path.join(tmp, "resp_missing.jsonl")  # reuse B's missing-response file
        od = os.path.join(tmp, "out_F")
        p = run_eval(dpath, rpath, od, allow_partial=True)
        check("F exit 0", p.returncode == 0, f"rc={p.returncode}\n{p.stdout[-400:]}")
        if os.path.exists(os.path.join(od, "summary.json")):
            s = load_json(os.path.join(od, "summary.json"))
            check("F full_coverage False", s.get("full_coverage") is False, str(s))
            check("F n_problems>0", s.get("n_problems", 0) > 0, str(s))

    finally:
        srv.shutdown()

    print()
    if failures:
        print(f"RESULT: {len(failures)} FAILURE(S): {failures}")
        return 1
    print("RESULT: ALL E2E COVERAGE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
