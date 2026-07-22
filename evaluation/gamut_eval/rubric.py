# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GAMUT rubric schema, parsing, and judge-prompt formatting.

Each example carries a rubric with three weighted tiers:

    Answer Critical  (default weight 0.6)
    Valuable         (default weight 0.3)
    Context          (default weight 0.1)

Each tier holds a list of rubric elements (an "Ingredient" requirement, a
short "Handle", and optional supporting "Specifics" citations). The judge prompt
and the weighted rubric scoring both depend on this tier structure and the
rubric counts, so keep the schema intact.
"""

from __future__ import annotations

import json
import logging
from typing import Any, List, Optional, Tuple

import pydantic
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Specific(BaseModel):
    """A specific supporting citation with exact text from a reference snippet."""

    Text: str = ""
    Citation: str = ""  # the referenced snippet id

    model_config = pydantic.ConfigDict(extra="ignore")


class RubricElement(BaseModel):
    """A single requirement a high-quality answer should satisfy."""

    Ingredient: str = ""
    Handle: str = ""
    Specifics: List[Specific] = Field(default_factory=list)

    model_config = pydantic.ConfigDict(extra="ignore")


class RubricOutput(BaseModel):
    """Complete per-example rubric."""

    Question: str = ""
    Answer_Critical: List[RubricElement] = Field(
        default_factory=list, alias="Answer Critical"
    )
    Valuable: List[RubricElement] = Field(default_factory=list)
    Context: List[RubricElement] = Field(default_factory=list)

    model_config = pydantic.ConfigDict(populate_by_name=True, extra="ignore")


# (display name, attribute) — order defines both prompt order and scoring order.
RUBRIC_TIERS: List[Tuple[str, str]] = [
    ("Answer Critical", "Answer_Critical"),
    ("Valuable", "Valuable"),
    ("Context", "Context"),
]

TIER_NAMES: List[str] = [d for d, _ in RUBRIC_TIERS]

_TIER_ATTR = {d: a for d, a in RUBRIC_TIERS}

# display name -> lowercase key used in JSON summaries
TIER_KEY = {
    "Answer Critical": "answer_critical",
    "Valuable": "valuable",
    "Context": "context",
}


def parse_rubrics(rubrics_raw: Any) -> Optional[RubricOutput]:
    """Parse a rubric into a validated ``RubricOutput``.

    Accepts a JSON string, an already-parsed dict, or a ``RubricOutput``.
    Returns ``None`` if the value is empty / unparseable / invalid.
    """
    if rubrics_raw is None:
        return None
    if isinstance(rubrics_raw, RubricOutput):
        return rubrics_raw
    if isinstance(rubrics_raw, str):
        s = rubrics_raw.strip()
        if not s:
            return None
        try:
            rubrics_raw = json.loads(s)
        except json.JSONDecodeError:
            logger.warning("Failed to parse rubrics JSON: %s...", s[:100])
            return None
    if isinstance(rubrics_raw, dict):
        try:
            return RubricOutput(**rubrics_raw)
        except pydantic.ValidationError as e:
            logger.warning("Rubric validation failed: %s", e)
            return None
    return None


def get_rubric_count(rubrics: RubricOutput, tier_display: str) -> int:
    attr = _TIER_ATTR[tier_display]
    return len(getattr(rubrics, attr, []))


def format_rubric_elements(rubrics: RubricOutput) -> Tuple[str, int]:
    """Render the rubric elements into the judge-prompt block.

    Returns ``(formatted_string, total_element_count)``.
    """
    lines: List[str] = []
    total_elements = 0
    element_idx = 0

    for display_name, attr_name in RUBRIC_TIERS:
        elements: List[RubricElement] = getattr(rubrics, attr_name, [])
        if not elements:
            continue
        lines.append(f"### {display_name}")
        for elem in elements:
            element_idx += 1
            total_elements += 1
            lines.append(f"{element_idx}. **[{elem.Handle}]** {elem.Ingredient}")
            for spec in elem.Specifics:
                if spec.Text:
                    lines.append(
                        f"   - Supporting evidence (ref {spec.Citation}): "
                        f'"{spec.Text}"'
                    )
            lines.append("")

    return "\n".join(lines), total_elements
