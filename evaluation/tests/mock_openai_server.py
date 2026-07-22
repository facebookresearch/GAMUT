# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Mock OpenAI-compatible /v1/chat/completions server for end-to-end testing.

Behaviors are keyed off markers embedded in the judge prompt (which echoes each
rubric's handles). This lets one server exercise many judge failure modes:

  * normal              -> emit a 'meets' verdict for every rubric handle
  * TRUNCATE            -> return finish_reason="length" with a cut-off JSON
                           (simulates hitting max_tokens)
  * DROP_ONE            -> omit one verdict (fewer verdicts than rubric elements)
  * EXTRA_ONE           -> emit a duplicate verdict (more than rubric elements)
  * BAD_VERDICT         -> emit an invalid verdict value
  * GARBAGE             -> return non-JSON prose (unparseable)
  * HTTP_500            -> return a 500 (exercise retry/error path)

The marker is chosen by the example id, passed through as a rubric handle.
"""
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer

MODE_MARKERS = ["TRUNCATE", "DROP_ONE", "EXTRA_ONE", "BAD_VERDICT", "GARBAGE", "HTTP_500"]


def _parse_prompt(user: str):
    """Return list of (tier, handle) parsed from the judge prompt block."""
    pairs = []
    cur = "Answer Critical"
    for line in user.splitlines():
        m = re.match(r"###\s+(.+)", line)
        if m:
            cur = m.group(1).strip()
        h = re.search(r"\*\*\[([^\]]+)\]\*\*", line)
        if h:
            pairs.append((cur, h.group(1)))
    return pairs


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        user = body["messages"][-1]["content"]
        pairs = _parse_prompt(user)
        mode = "normal"
        for mk in MODE_MARKERS:
            if any(mk in h for _, h in pairs):
                mode = mk
                break

        if mode == "HTTP_500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"internal"}')
            return

        evals = [{"tier": c, "handle": h, "verdict": "meets",
                  "justification": "ok"} for c, h in pairs]

        finish_reason = "stop"
        if mode == "DROP_ONE" and evals:
            evals = evals[:-1]                       # too few verdicts
        elif mode == "EXTRA_ONE" and evals:
            evals = evals + [evals[0]]               # too many verdicts
        elif mode == "BAD_VERDICT" and evals:
            evals[0]["verdict"] = "kinda_meets"      # invalid value
        content = "```json\n" + json.dumps({"evaluations": evals}) + "\n```"

        if mode == "GARBAGE":
            content = "I think the answer is pretty good overall, no JSON here."
        elif mode == "TRUNCATE":
            # Cut the JSON mid-object AND report length truncation.
            full = json.dumps({"evaluations": evals})
            content = "```json\n" + full[: max(10, len(full) // 2)]
            finish_reason = "length"

        out = {"id": "cmpl-mock", "object": "chat.completion",
               "choices": [{"index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": finish_reason}]}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
