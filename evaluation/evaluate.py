#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GAMUT public evaluation script.

Given (1) a benchmark dataset with per-example rubrics, (2) a JSONL of model
responses, and (3) an OpenAI-compatible judge endpoint, this runs the judge over
every example, applies the weighted rubric scoring, writes the raw
per-example judge results to a JSONL, and prints + saves a summary with the
final metric.

Example
-------
    export OPENAI_API_KEY=sk-...
    python evaluate.py \
        --dataset facebook/GAMUT \
        --responses my_model_responses.jsonl \
        --judge-model gpt-4o \
        --output-dir results/my_model

    # vLLM / self-hosted judge (OpenAI-compatible):
    python evaluate.py \
        --dataset data/gamut.jsonl \
        --responses my_model_responses.jsonl \
        --judge-model Qwen/Qwen2.5-72B-Instruct \
        --base-url http://localhost:8000/v1 \
        --output-dir results/my_model
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

from gamut_eval.data import load_dataset_examples, load_response_rows
from gamut_eval.judge import Judge, JudgeConfig
from gamut_eval.rubric import (
    TIER_NAMES,
    RUBRIC_TIERS,
    parse_rubrics,
)
from gamut_eval.scoring import (
    DEFAULT_CONTRADICTION_PENALTY,
    DEFAULT_WEIGHTS,
    compute_metrics,
)
from gamut_eval.validation import (
    coverage_problems,
    find_duplicate_ids,
    summarize_problems,
    validate_records,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate model responses against GAMUT rubrics with an "
                    "LLM judge (OpenAI-compatible API).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Inputs
    p.add_argument("--dataset", required=True,
                   help="HuggingFace dataset name, or a local .jsonl/.csv path.")
    p.add_argument("--split", default="test",
                   help="Dataset split (HuggingFace datasets only).")
    p.add_argument("--hf-config", default=None,
                   help="Optional HuggingFace dataset config name.")
    p.add_argument("--responses", required=True,
                   help="Path to the model-response JSONL (see README for format).")
    p.add_argument("--limit", type=int, default=None,
                   help="Evaluate at most this many examples (debugging).")
    # Judge (OpenAI-compatible)
    p.add_argument("--judge-model", required=True,
                   help="Judge model id (e.g. gpt-4o, or a vLLM-served model).")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"),
                   help="OpenAI-compatible base URL. Omit for api.openai.com; "
                        "set to e.g. http://localhost:8000/v1 for vLLM.")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY",
                   help="Env var holding the API key.")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--no-temperature", action="store_true",
                   help="Do not send a temperature field (some models reject it).")
    p.add_argument("--concurrency", type=int, default=8,
                   help="Number of concurrent judge requests.")
    p.add_argument("--max-retries", type=int, default=5)
    p.add_argument("--timeout", type=float, default=180.0)
    # Scoring hyperparameters
    p.add_argument("--weight-answer-critical", type=float,
                   default=DEFAULT_WEIGHTS["Answer Critical"])
    p.add_argument("--weight-valuable", type=float,
                   default=DEFAULT_WEIGHTS["Valuable"])
    p.add_argument("--weight-context", type=float,
                   default=DEFAULT_WEIGHTS["Context"])
    p.add_argument("--contradiction-penalty", type=float,
                   default=DEFAULT_CONTRADICTION_PENALTY,
                   help="Value assigned to a 'contradicts' verdict (negative).")
    # Output
    p.add_argument("--output-dir", required=True,
                   help="Directory for raw per-example results + summary.")
    p.add_argument("--allow-partial", action="store_true",
                   help="Downgrade coverage/integrity violations from a hard "
                        "error to a warning and report the metric anyway. By "
                        "default the run FAILS (exit 2) if any example would be "
                        "silently dropped or partially scored.")
    return p.parse_args(argv)


def _log(msg: str) -> None:
    print(msg, flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    weights = {
        "Answer Critical": args.weight_answer_critical,
        "Valuable": args.weight_valuable,
        "Context": args.weight_context,
    }

    _log(f"Loading dataset: {args.dataset}")
    examples = load_dataset_examples(
        args.dataset, split=args.split, hf_config=args.hf_config, limit=args.limit
    )
    _log(f"  {len(examples)} examples")

    _log(f"Loading responses: {args.responses}")
    response_rows = load_response_rows(args.responses)
    _log(f"  {len(response_rows)} responses")

    # ---- coverage validation: dataset ids <-> response ids, one-to-one ----
    dataset_ids = [ex["id"] for ex in examples]
    response_ids = [r["id"] for r in response_rows]
    dataset_dups = find_duplicate_ids(dataset_ids)
    response_dups = find_duplicate_ids(response_ids)
    cov_problems = coverage_problems(
        dataset_ids, dataset_dups, response_ids, response_dups
    )

    # Build the id->response map (last wins; dup detection already recorded).
    responses = {r["id"]: r["response"] for r in response_rows}

    # Join dataset examples with model responses on id.
    tasks: List[Dict[str, Any]] = []
    for ex in examples:
        tasks.append({
            "id": ex["id"],
            "question": ex["question"],
            "rubrics": ex["rubrics"],
            "response": responses.get(ex["id"], ""),
        })

    judge = Judge(JudgeConfig(
        model=args.judge_model,
        base_url=args.base_url,
        api_key=os.environ.get(args.api_key_env),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_retries=args.max_retries,
        timeout=args.timeout,
        send_temperature=not args.no_temperature,
    ))

    _log(f"Judging with model='{args.judge_model}' "
         f"base_url={args.base_url or 'api.openai.com'} "
         f"concurrency={args.concurrency}")

    def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        rubrics = parse_rubrics(task["rubrics"])
        rec: Dict[str, Any] = {
            "id": task["id"],
            "question": task["question"],
            "response": task["response"],
            "rubrics": task["rubrics"],
            "judge_model": args.judge_model,
        }
        if rubrics is None:
            rec.update({"judge_evaluations": [], "judge_raw": "",
                        "judge_error": "unparseable rubrics", "finish_reason": None})
            return rec
        expected = sum(len(getattr(rubrics, attr, [])) for _, attr in RUBRIC_TIERS)
        result = judge.score_one(
            task["question"], task["response"], rubrics,
            expected_verdicts=expected,
        )
        rec.update(result)
        return rec

    records: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    done = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(_run_one, t): i for i, t in enumerate(tasks)}
        for fut in as_completed(futures):
            i = futures[fut]
            records[i] = fut.result()
            done += 1
            if done % 25 == 0 or done == len(tasks):
                _log(f"  judged {done}/{len(tasks)}")
    records = [r for r in records if r is not None]

    # ---- integrity validation on the judged records ----
    rec_problems = validate_records(records)
    all_problems = cov_problems + rec_problems

    n_errors = sum(1 for r in records if r.get("judge_error"))

    # Always write the raw per-example results first, so nothing is lost even
    # if we abort on validation.
    os.makedirs(args.output_dir, exist_ok=True)
    raw_path = os.path.join(args.output_dir, "per_example_results.jsonl")
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write a machine-readable validation report.
    problems_path = os.path.join(args.output_dir, "validation_report.json")
    with open(problems_path, "w", encoding="utf-8") as f:
        json.dump({
            "n_dataset_examples": len(examples),
            "n_responses": len(response_rows),
            "n_judged_records": len(records),
            "n_problems": len(all_problems),
            "problems": [
                {"id": p.example_id, "kind": p.kind, "detail": p.detail}
                for p in all_problems
            ],
        }, f, indent=2, ensure_ascii=False)

    # ---- coverage/integrity gate: refuse to report a metric on any drop ----
    if all_problems:
        _log("")
        _log("!" * 60)
        _log("COVERAGE / INTEGRITY PROBLEMS DETECTED")
        _log("!" * 60)
        _log(summarize_problems(all_problems))
        _log(f"  full report -> {problems_path}")
        if not args.allow_partial:
            _log("")
            _log("ABORTING without reporting a metric: some examples would be "
                 "silently dropped or partially scored. Fix the inputs (or pass "
                 "--allow-partial to override) and re-run.")
            _log(f"  raw results -> {raw_path}")
            return 2
        _log("")
        _log("--allow-partial set: continuing DESPITE the problems above. The "
             "reported metric does NOT cover all examples.")

    # Number of examples that must be scored for a complete run.
    n_expected = len(examples)
    metrics = compute_metrics(records, weights, args.contradiction_penalty)
    full_coverage = (
        not all_problems
        and metrics["n_scored"] == n_expected
        and metrics["n_skipped"] == 0
    )

    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "responses_file": args.responses,
        "judge_model": args.judge_model,
        "base_url": args.base_url,
        "weights": weights,
        "contradiction_penalty": args.contradiction_penalty,
        "final_score": metrics["mean_weighted_score"],
        "full_coverage": full_coverage,
        "n_expected": n_expected,
        "n_total": metrics["n_total"],
        "n_scored": metrics["n_scored"],
        "n_skipped": metrics["n_skipped"],
        "n_judge_errors": n_errors,
        "n_problems": len(all_problems),
        "mean_tier_scores": metrics["mean_tier_scores"],
        "verdict_totals": metrics["verdict_totals"],
    }
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- print summary ----
    cs = metrics["mean_tier_scores"]
    vt = metrics["verdict_totals"]
    _log("")
    _log("=" * 60)
    _log("GAMUT EVALUATION SUMMARY")
    _log("=" * 60)
    _log(f"  dataset            : {args.dataset} (split={args.split})")
    _log(f"  judge model        : {args.judge_model}")
    _log(f"  examples scored    : {metrics['n_scored']}/{n_expected} "
         f"(skipped={metrics['n_skipped']}, judge_errors={n_errors}, "
         f"problems={len(all_problems)})")
    _log(f"  full coverage      : {full_coverage}")
    _log(f"  weights            : AC={weights['Answer Critical']:.2f} "
         f"V={weights['Valuable']:.2f} C={weights['Context']:.2f} "
         f"| contradiction={args.contradiction_penalty}")
    _log("  tier means     : "
         f"AC={cs.get('answer_critical', 0.0):+.4f} "
         f"V={cs.get('valuable', 0.0):+.4f} "
         f"C={cs.get('context', 0.0):+.4f}")
    _log(f"  verdicts           : meets={vt['meets']} "
         f"partial={vt['partially_meets']} missing={vt['missing']} "
         f"contradicts={vt['contradicts']} unknown={vt['unknown']}")
    _log("-" * 60)
    _log(f"  FINAL SCORE        : {metrics['mean_weighted_score']:+.4f}")
    if not full_coverage:
        _log("  ** PARTIAL COVERAGE — metric does NOT cover all examples **")
    _log("=" * 60)
    _log(f"  raw results       -> {raw_path}")
    _log(f"  summary json      -> {summary_path}")
    _log(f"  validation report -> {problems_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
