# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Judge prompt, response parsing, and the OpenAI-compatible judge client.

The judge is TEXT-ONLY: it reasons over the question, the model's answer, and
the formatted rubric elements (it does NOT see any image). It returns a 4-way
verdict per rubric element as a JSON object.

The client speaks the OpenAI Chat Completions API, which is the de-facto
standard: it works unchanged against OpenAI, Azure OpenAI, vLLM
(``--api-key`` + ``/v1``), Together, Fireworks, Groq, OpenRouter, Ollama, and
most other inference servers. Point ``--base-url`` at your server and set the
matching API-key env var.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from .rubric import RubricOutput, format_rubric_elements, parse_rubrics

# ===========================================================================
# Judge prompt
# ===========================================================================

JUDGE_SYSTEM_PROMPT = """\
You are a rigorous and objective evaluator. Your task is to judge whether \
an answer adequately addresses specific rubric requirements.

You must evaluate holistically, not mechanistically. Your goal is to assess \
whether the answer would be genuinely useful and accurate to a reader asking \
this question — not to perform literal string matching against rubric text.

You must evaluate each rubric element independently and provide a structured \
verdict."""

JUDGE_PROMPT_TEMPLATE = """\
## Question
{question}

## Rubric Requirements
The following rubric elements define what a high-quality answer should contain. \
Each element has an "Ingredient" (the requirement) and optionally "Specifics" \
(supporting citations from reference materials).

{formatted_rubrics}

## Answer to Evaluate
{llm_answer}

## Task
For EACH rubric element listed above, determine whether the answer:
- **meets**: The answer substantively satisfies this rubric requirement. The \
relevant information is present and correct.
- **partially_meets**: The answer addresses this rubric requirement but with \
insufficient specificity, vague approximation, or only partial coverage. \
The reader gets directionally correct information but not the full or precise \
detail the rubric requires.
- **missing**: The answer does not address this rubric requirement at all. The \
relevant information is entirely absent.
- **contradicts**: The answer contains information that MATERIALLY contradicts \
this rubric requirement in a way that would mislead the reader.

**Guidance and examples:**

"meets" vs "partially_meets":
- Rubric requires species "Daviesia longifolia", answer says "Daviesia \
longifolia" → meets. Answer says "a Daviesia species" → partially_meets \
(right genus, missing species). Answer says "Bossiaea ensata" → contradicts \
(wrong genus entirely).
- Rubric requires "269 cu in displacement", answer says "268.5 cu in" or \
"around 270" → meets (trivial rounding, reader not misled). Answer says \
"between 250 and 300 cu in" → partially_meets (correct range but too vague \
to be useful). Answer says "340 cu in" → contradicts.
- Rubric requires "PhD focused on British and American naval history", answer \
says "PhD in History" → partially_meets (right field, missing the specific \
focus area).

"missing" vs "partially_meets":
- If the answer says nothing at all about the topic → missing.
- If the answer touches on the topic but with wrong specifics or insufficient \
detail → partially_meets.

"contradicts" — use ONLY for substantive factual errors:
- Wrong identification (e.g. Gala apple when it's Honeycrisp).
- Wrong dates, wrong people, fabricated claims.
- Do NOT use "contradicts" for trivial numerical rounding, minor unit \
conversions, or inconsequential precision differences.
- When in doubt, ask: "Would a knowledgeable reader consider this answer \
materially wrong on this point?" If no, it is not a contradiction.

Output your evaluation as a JSON object with the following structure:
```json
{{
  "evaluations": [
    {{
      "tier": "<Answer Critical | Valuable | Context>",
      "handle": "<rubric handle>",
      "verdict": "<meets | partially_meets | missing | contradicts>",
      "justification": "<1-2 sentence explanation>"
    }}
  ]
}}
```

IMPORTANT:
- Evaluate EVERY rubric element listed above. Do not skip any.
- Output ONLY the JSON object, no other text before or after it.
- Evaluate the quality and factuality of the response holistically, not \
mechanistically."""


def build_judge_prompt(question: str, llm_answer: str, rubrics: RubricOutput) -> str:
    formatted_rubrics, _ = format_rubric_elements(rubrics)
    return JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        llm_answer=llm_answer or "(no answer)",
        formatted_rubrics=formatted_rubrics,
    )


# ===========================================================================
# Response parsing (tolerant of fences / prose / trailing commas)
# ===========================================================================

def parse_judge_response(response_text: str) -> Optional[dict]:
    if not response_text:
        return None
    text = response_text.strip()

    if "```json" in text:
        text = text.split("```json", 1)[1]
        if "```" in text:
            text = text.split("```", 1)[0]
    elif "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1]
        elif len(parts) == 2:
            text = parts[1]
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    if match:
        cleaned = re.sub(r",\s*([}\]])", r"\1", match.group())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass
    return None


def parse_judge_evaluations(raw: str) -> List[Dict[str, Any]]:
    obj = parse_judge_response(raw)
    if not obj or not isinstance(obj, dict):
        return []
    evals = obj.get("evaluations")
    if not isinstance(evals, list):
        return []
    cleaned: List[Dict[str, Any]] = []
    for e in evals:
        if not isinstance(e, dict):
            continue
        cleaned.append({
            "tier": e.get("tier", ""),
            "handle": e.get("handle", ""),
            "verdict": e.get("verdict", ""),
            "justification": e.get("justification", ""),
        })
    return cleaned


# ===========================================================================
# OpenAI-compatible judge client
# ===========================================================================

@dataclass
class JudgeConfig:
    model: str
    base_url: Optional[str] = None       # None -> api.openai.com; else vLLM/etc.
    api_key: Optional[str] = None        # falls back to OPENAI_API_KEY env
    temperature: float = 0.0
    max_tokens: int = 4096
    max_retries: int = 5
    timeout: float = 180.0
    send_temperature: bool = True        # some models reject a temperature field


class Judge:
    """Calls an OpenAI-compatible chat-completions endpoint to score one answer."""

    def __init__(self, config: JudgeConfig):
        self.config = config
        self._client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,  # OpenAI() also reads OPENAI_API_KEY if None
            timeout=config.timeout,
            max_retries=0,  # we do our own retry/backoff below
        )

    def _chat(self, system: str, user: str) -> Tuple[str, Optional[str]]:
        """Return ``(content, finish_reason)`` from one chat completion."""
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self.config.max_tokens,
        }
        if self.config.send_temperature:
            kwargs["temperature"] = self.config.temperature
        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        content = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        return content, finish_reason

    def score_one(
        self,
        question: str,
        answer: str,
        rubrics: RubricOutput,
        expected_verdicts: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Score one example.

        Returns ``{judge_evaluations, judge_raw, judge_error, finish_reason}``.

        ``expected_verdicts`` is the number of rubric elements for this example.
        When provided, a response is only accepted if it produced exactly that
        many verdicts. A ``finish_reason`` of ``"length"`` (the judge hit
        ``max_tokens`` and was truncated) is ALWAYS treated as an error and
        retried — never silently accepted, even if a partial JSON happened to
        parse. This is the failure mode where a truncated judge output would
        otherwise yield too few verdicts and get silently padded downstream.
        """
        prompt = build_judge_prompt(question, answer, rubrics)
        last_err: Optional[str] = None
        last_finish: Optional[str] = None
        last_raw: str = ""
        for attempt in range(self.config.max_retries):
            try:
                raw, finish_reason = self._chat(JUDGE_SYSTEM_PROMPT, prompt)
                last_raw, last_finish = raw, finish_reason

                # Truncated output (hit max_tokens): never trust it.
                if finish_reason == "length":
                    last_err = ("judge output truncated (finish_reason=length; "
                                "raise --max-tokens)")
                    time.sleep(min(2 ** attempt, 30))
                    continue

                evals = parse_judge_evaluations(raw)
                if not evals:
                    last_err = "no parseable evaluations"
                    time.sleep(min(2 ** attempt, 30))
                    continue

                # Incomplete verdict set (fewer/more than rubric elements):
                # reject rather than let it be silently padded/truncated later.
                if expected_verdicts is not None and len(evals) != expected_verdicts:
                    last_err = (f"verdict count mismatch: got {len(evals)}, "
                                f"expected {expected_verdicts}")
                    time.sleep(min(2 ** attempt, 30))
                    continue

                return {"judge_evaluations": evals, "judge_raw": raw,
                        "judge_error": None, "finish_reason": finish_reason}
            except Exception as e:  # noqa: BLE001 - report, then retry
                last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(2 ** attempt, 30))
        return {"judge_evaluations": [], "judge_raw": last_raw,
                "judge_error": last_err, "finish_reason": last_finish}
