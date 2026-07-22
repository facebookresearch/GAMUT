# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Strict coverage + integrity validation.

The evaluator must never *silently* drop an example. Before a metric is
reported, every dataset example must have:

  * exactly one model response (no missing, no duplicate ids), and
  * exactly one judge record that:
      - parsed successfully (no judge error),
      - has a parseable rubric,
      - produced a verdict for EVERY rubric element (the verdict count must
        match the rubric element count per tier and in total), and
      - used only valid verdict values.

Verdicts are aligned to rubric elements by COUNT within each tier — which
is exactly what scoring consumes. We deliberately do NOT match on the rubric
"handle": handles are a human-readable label, are not guaranteed unique within
a tier, and are not annotated to the rubric-text standard, so matching on
them would be both unnecessary and fragile.

Any violation is collected as a ``Problem``. ``evaluate.py`` refuses to report a
metric if any problems remain (unless ``--allow-partial`` is passed, which
downgrades them to warnings).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from .rubric import RUBRIC_TIERS, RubricOutput, parse_rubrics

VALID_VERDICTS = {"meets", "partially_meets", "missing", "contradicts"}


@dataclass
class Problem:
    example_id: str
    kind: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.kind}] id={self.example_id}: {self.detail}"


def find_duplicate_ids(ids: Sequence[str]) -> List[str]:
    seen: Dict[str, int] = {}
    for i in ids:
        seen[i] = seen.get(i, 0) + 1
    return sorted([i for i, n in seen.items() if n > 1])


def coverage_problems(
    dataset_ids: Sequence[str],
    dataset_dup_ids: Sequence[str],
    response_ids: Sequence[str],
    response_dup_ids: Sequence[str],
) -> List[Problem]:
    """Check that dataset ids and response ids line up one-to-one."""
    problems: List[Problem] = []

    for dup in dataset_dup_ids:
        problems.append(Problem(dup, "duplicate_dataset_id",
                                "id appears more than once in the dataset"))
    for dup in response_dup_ids:
        problems.append(Problem(dup, "duplicate_response_id",
                                "id appears more than once in the responses file"))

    ds = set(dataset_ids)
    rs = set(response_ids)
    for missing in sorted(ds - rs):
        problems.append(Problem(missing, "missing_response",
                                "dataset example has no matching response"))
    for extra in sorted(rs - ds):
        problems.append(Problem(extra, "orphan_response",
                                "response id has no matching dataset example"))
    return problems


def verdict_count_by_tier(evaluations: List[Dict[str, Any]]) -> Dict[str, int]:
    counts = {display: 0 for display, _ in RUBRIC_TIERS}
    for ev in evaluations:
        cat = ev.get("tier", "")
        if cat in counts:
            counts[cat] += 1
    return counts


def record_problems(record: Dict[str, Any]) -> List[Problem]:
    """Validate a single judged record for integrity + full verdict coverage."""
    rid = str(record.get("id") or record.get("session_id") or "?")
    problems: List[Problem] = []

    # 1. Judge error surfaced by the client (network / no parse / etc.)
    if record.get("judge_error"):
        problems.append(Problem(rid, "judge_error", str(record["judge_error"])))
        return problems  # nothing else is trustworthy

    # 2. Rubric must parse.
    rubric = parse_rubrics(record.get("rubrics", ""))
    if rubric is None:
        problems.append(Problem(rid, "unparseable_rubric",
                                "rubric could not be parsed"))
        return problems

    evaluations = record.get("judge_evaluations", [])
    if not evaluations:
        problems.append(Problem(rid, "no_evaluations",
                                "judge returned no evaluations"))
        return problems

    # 3. Verdict values must all be valid.
    for ev in evaluations:
        v = str(ev.get("verdict", "")).lower().strip()
        if v not in VALID_VERDICTS:
            problems.append(Problem(
                rid, "invalid_verdict",
                f"handle={ev.get('handle')!r} verdict={ev.get('verdict')!r}"))

    # 4. Per-tier and total verdict counts must match the rubric exactly.
    #    We align verdicts to rubric elements by COUNT within each tier
    #    (which is exactly what scoring consumes), NOT by handle. Handles are a
    #    human-readable label only: they are not guaranteed unique within a
    #    tier and are not annotated to the same standard as the rubric text,
    #    so matching on them is both unnecessary and fragile.
    total_rubric = 0
    ev_by_cat = verdict_count_by_tier(evaluations)
    for display, attr in RUBRIC_TIERS:
        rub_elems = getattr(rubric, attr, [])
        n_rub = len(rub_elems)
        total_rubric += n_rub
        n_ev = ev_by_cat[display]
        if n_ev != n_rub:
            problems.append(Problem(
                rid, "verdict_count_mismatch",
                f"tier '{display}': {n_ev} verdicts for {n_rub} "
                f"rubric elements"))

    if len(evaluations) != total_rubric:
        problems.append(Problem(
            rid, "total_verdict_mismatch",
            f"{len(evaluations)} verdicts for {total_rubric} total rubric "
            f"elements"))

    return problems


def validate_records(records: List[Dict[str, Any]]) -> List[Problem]:
    problems: List[Problem] = []
    for rec in records:
        problems.extend(record_problems(rec))
    return problems


def summarize_problems(problems: List[Problem], max_show: int = 50) -> str:
    if not problems:
        return "no problems"
    by_kind: Dict[str, int] = {}
    for p in problems:
        by_kind[p.kind] = by_kind.get(p.kind, 0) + 1
    lines = [f"{len(problems)} problem(s) across {len(by_kind)} kind(s):"]
    for kind, n in sorted(by_kind.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {kind}: {n}")
    lines.append("")
    lines.append(f"first {min(max_show, len(problems))}:")
    for p in problems[:max_show]:
        lines.append(f"  {p}")
    if len(problems) > max_show:
        lines.append(f"  ... and {len(problems) - max_show} more")
    return "\n".join(lines)
