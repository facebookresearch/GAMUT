# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the coverage/integrity validation, incl. real-judge quirks."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gamut_eval.validation import (  # noqa: E402
    coverage_problems,
    find_duplicate_ids,
    record_problems,
)

RUBRIC = {
    "Answer Critical": [
        {"Handle": "Species", "Ingredient": "x"},
        {"Handle": "Mature Height", "Ingredient": "y"},
    ],
    "Valuable": [{"Handle": "Range", "Ingredient": "z"}],
    "Context": [{"Handle": "Longevity", "Ingredient": "w"}],
}


def _rec(evals, **extra):
    r = {"id": "e1", "rubrics": json.dumps(RUBRIC),
         "judge_evaluations": evals, "judge_error": None}
    r.update(extra)
    return r


def _all_meets(handle_fmt="{}"):
    return [
        {"tier": "Answer Critical", "handle": handle_fmt.format("Species"), "verdict": "meets"},
        {"tier": "Answer Critical", "handle": handle_fmt.format("Mature Height"), "verdict": "meets"},
        {"tier": "Valuable", "handle": handle_fmt.format("Range"), "verdict": "meets"},
        {"tier": "Context", "handle": handle_fmt.format("Longevity"), "verdict": "meets"},
    ]


def check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


def main():
    ok = True

    # 1. Clean record -> no problems.
    ok &= check("clean record: 0 problems", record_problems(_rec(_all_meets())) == [])

    # 2. Handle formatting is IGNORED — validation aligns by count, not handle.
    #    Bracketed handles (real gpt-4o behavior) -> still 0 problems.
    p = record_problems(_rec(_all_meets("[{}]")))
    ok &= check("bracketed handles tolerated (handle not checked)", p == [])

    # 3. Bold+bracket + case variation -> still 0.
    p = record_problems(_rec(_all_meets("**[{}]**")).copy())
    ok &= check("markdown-wrapped handles tolerated", p == [])

    # 3b. Arbitrary / wrong handle text -> still 0 problems, because scoring
    #     never keys off the handle. Only the per-tier verdict COUNT matters.
    ev = _all_meets(); ev[0]["handle"] = "Totally Different"
    p = record_problems(_rec(ev))
    ok &= check("arbitrary handle text ignored (count-based)", p == [])

    # 3c. Duplicate handles within a tier (real rubrics contain these) ->
    #     still 0 problems; each verdict counts as a distinct element.
    ev = _all_meets()
    ev[0]["handle"] = "Dup"; ev[1]["handle"] = "Dup"
    p = record_problems(_rec(ev))
    ok &= check("duplicate handles within tier tolerated", p == [])

    # 4. Missing one verdict -> flagged by COUNT mismatch.
    p = record_problems(_rec(_all_meets()[:-1]))
    ok &= check("dropped verdict flagged", any(
        x.kind in ("verdict_count_mismatch", "total_verdict_mismatch") for x in p))

    # 4b. Extra verdict -> flagged by COUNT mismatch.
    p = record_problems(_rec(_all_meets() + [{"tier": "Context", "handle": "x", "verdict": "meets"}]))
    ok &= check("extra verdict flagged", any(
        x.kind in ("verdict_count_mismatch", "total_verdict_mismatch") for x in p))

    # 5. Invalid verdict value -> flagged.
    ev = _all_meets(); ev[0]["verdict"] = "kinda"
    p = record_problems(_rec(ev))
    ok &= check("invalid verdict flagged", any(x.kind == "invalid_verdict" for x in p))

    # 6. judge_error short-circuits.
    p = record_problems(_rec([], judge_error="boom"))
    ok &= check("judge_error flagged", len(p) == 1 and p[0].kind == "judge_error")

    # 8. Coverage: duplicates + missing + orphan.
    dups = find_duplicate_ids(["a", "a", "b"])
    ok &= check("dup detection", dups == ["a"])
    cp = coverage_problems(["a", "b"], [], ["a"], [])
    ok &= check("missing response flagged", any(x.kind == "missing_response" for x in cp))
    cp = coverage_problems(["a"], [], ["a", "c"], [])
    ok &= check("orphan response flagged", any(x.kind == "orphan_response" for x in cp))

    print("\n" + ("ALL VALIDATION UNIT TESTS PASSED" if ok else "SOME TESTS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
