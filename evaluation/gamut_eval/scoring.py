# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Rubric scoring + aggregate metrics.

Each rubric element (a compiled binary check) receives one of four verdicts,
mapped to a value:

    meets            -> +1.0
    partially_meets  -> +λ    (default λ = 0.5, partial credit)
    missing          ->  0.0
    contradicts      -> μ     (default μ = -2.0, contradiction penalty)

Per-tier score, with M/P/S/C = counts of meets/partial/missing/contradicts:

    score = (M + λ*P + μ*C) / (M + P + S + |μ|*C)      (0.0 if empty)

The per-example score is the weighted sum of the per-tier scores using the
tier weights (default Answer Critical = 0.6 / Valuable = 0.3 /
Context = 0.1). Tiers with no rubric elements for a given example are
dropped and the remaining weights are renormalized.

Two behaviors are load-bearing and must not change:
  1. If the judge returns fewer verdicts than a tier has rubric elements,
     the missing ones are padded with "missing".
  2. Weight renormalization is over the tiers that actually HAVE rubric
     elements (from the parsed rubric), not over whatever the judge emitted.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .rubric import (
    TIER_NAMES,
    TIER_KEY,
    RubricOutput,
    get_rubric_count,
    parse_rubrics,
)

# Defaults (overridable via CLI / function args).
DEFAULT_WEIGHTS: Dict[str, float] = {
    "Answer Critical": 0.6,
    "Valuable": 0.3,
    "Context": 0.1,
}
DEFAULT_CONTRADICTION_PENALTY: float = -2.0

VERDICT_VALUES = {"meets", "partially_meets", "missing", "contradicts"}


def tier_score(verdicts: List[str], mu: float) -> float:
    m = sum(1 for v in verdicts if v == "meets")
    p = sum(1 for v in verdicts if v == "partially_meets")
    s = sum(1 for v in verdicts if v == "missing")
    c = sum(1 for v in verdicts if v == "contradicts")
    numerator = m * 1.0 + p * 0.5 + s * 0.0 + c * mu
    denominator = m + p + s + c * abs(mu)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_example_score(
    evaluations: List[Dict[str, Any]],
    rubrics: RubricOutput,
    weights: Optional[Dict[str, float]] = None,
    contradiction_penalty: float = DEFAULT_CONTRADICTION_PENALTY,
) -> Dict[str, Any]:
    """Weighted rubric score for a single example."""
    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    evals_by_tier: Dict[str, List[Dict]] = {c: [] for c in TIER_NAMES}
    for ev in evaluations:
        cat = ev.get("tier", "")
        if cat in evals_by_tier:
            evals_by_tier[cat].append(ev)

    active_tiers = {}
    for cat in TIER_NAMES:
        if get_rubric_count(rubrics, cat) > 0:
            active_tiers[cat] = True

    if len(active_tiers) < len(TIER_NAMES):
        total_active_weight = sum(weights[c] for c in active_tiers)
        if total_active_weight > 0:
            adjusted_weights = {
                c: weights[c] / total_active_weight for c in active_tiers
            }
        else:
            adjusted_weights = {
                c: 1.0 / len(active_tiers) for c in active_tiers
            }
    else:
        adjusted_weights = weights.copy()

    tier_scores: Dict[str, float] = {}
    tier_details: Dict[str, Any] = {}
    for cat in TIER_NAMES:
        n_rubrics = get_rubric_count(rubrics, cat)
        if n_rubrics == 0:
            tier_details[cat] = {
                "n_rubrics": 0, "avg_score": None, "weight": 0.0, "verdicts": [],
            }
            continue
        verdicts = [
            ev.get("verdict", "").lower().strip() for ev in evals_by_tier[cat]
        ]
        while len(verdicts) < n_rubrics:
            verdicts.append("missing")
        cat_score = tier_score(verdicts, contradiction_penalty)
        cat_weight = adjusted_weights.get(cat, 0.0)
        tier_scores[cat] = cat_score * cat_weight
        tier_details[cat] = {
            "n_rubrics": n_rubrics,
            "avg_score": cat_score,
            "weight": cat_weight,
            "verdicts": verdicts,
        }

    return {
        "overall_score": sum(tier_scores.values()),
        "tier_details": tier_details,
        "tier_scores": tier_scores,
    }


def compute_metrics(
    records: List[Dict[str, Any]],
    weights: Optional[Dict[str, float]] = None,
    contradiction_penalty: float = DEFAULT_CONTRADICTION_PENALTY,
) -> Dict[str, Any]:
    """Aggregate metrics over evaluated records.

    Each record must have ``judge_evaluations`` and the original ``rubrics``.
    Records with no rubrics or no evaluations are skipped for scoring but still
    counted in ``n_total``.
    """
    all_scores: List[float] = []
    per_example: List[Dict[str, Any]] = []
    n_skipped = 0
    tier_totals: Dict[str, List[float]] = {c: [] for c in TIER_NAMES}

    for i, record in enumerate(records):
        evaluations = record.get("judge_evaluations", [])
        rubrics = parse_rubrics(record.get("rubrics", ""))
        sid = record.get("id") or record.get("session_id") or str(i)
        if not rubrics or not evaluations:
            n_skipped += 1
            per_example.append({
                "id": sid,
                "weighted_score": None,
                "skipped": True,
                "reason": "no rubrics" if not rubrics else "no evaluations",
            })
            continue
        result = compute_example_score(
            evaluations, rubrics, weights, contradiction_penalty
        )
        all_scores.append(result["overall_score"])
        for cat in TIER_NAMES:
            d = result["tier_details"][cat]
            if d["avg_score"] is not None:
                tier_totals[cat].append(d["avg_score"])
        cs_lower = {
            TIER_KEY[c]: result["tier_details"][c]["avg_score"]
            for c in TIER_NAMES
            if result["tier_details"][c]["avg_score"] is not None
        }
        per_example.append({
            "id": sid,
            "weighted_score": result["overall_score"],
            "skipped": False,
            "tier_scores": cs_lower,
        })

    mean_score = sum(all_scores) / len(all_scores) if all_scores else 0.0

    mean_tier_scores: Dict[str, float] = {}
    for cat in TIER_NAMES:
        vals = tier_totals[cat]
        if vals:
            mean_tier_scores[TIER_KEY[cat]] = sum(vals) / len(vals)

    verdict_totals = {"meets": 0, "partially_meets": 0, "missing": 0,
                      "contradicts": 0, "unknown": 0}
    for record in records:
        for ev in record.get("judge_evaluations", []):
            v = ev.get("verdict", "").lower().strip()
            verdict_totals[v if v in verdict_totals else "unknown"] += 1

    return {
        "n_total": len(records),
        "n_scored": len(all_scores),
        "n_skipped": n_skipped,
        "mean_weighted_score": mean_score,
        "mean_tier_scores": mean_tier_scores,
        "verdict_totals": verdict_totals,
        "per_example": per_example,
    }
