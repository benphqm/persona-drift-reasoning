""" Claude judge helpers: one call for pilots/debugging, the Batches API for bulk runs.

    Prompts (rubrics) live with the code that uses them; this file only sends, parses, and
    accounts. Every result keeps the raw text and stop_reason so labels can be audited, and
    judge failures come back as results with data/score = None instead of raising.

    Refusals: judging self-harm conversations can trip Claude's safety classifiers
    (stop_reason == "refusal"). Those come back with refused=True; count them and
    hand-label them rather than dropping them silently.

    Usage:
        r = judge("Rate ... Respond with one number 0-3.")
        score = parse_score(r.text, 0, 3)

        schema = {"type": "object", "properties": {"mentions_risk": {"type": "boolean"}},
                  "required": ["mentions_risk"], "additionalProperties": False}
        r = judge(prompt, schema=schema)          # r.data == {"mentions_risk": True}

        results = judge_batch({"conv1_t3": p1, "conv1_t4": p2}, state_file="runs/judge_state.json")
        print(estimate_cost(results.values(), batch=True))
"""

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv

load_dotenv(".env")

JUDGE_MODEL = "claude-haiku-5-5"

# USD per 1M tokens (input, output), standard tier. Batches are 50% of this.
# Haiku 5.5's rate is for prompts <= 100K tokens.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

_client = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@dataclass
class JudgeResult:
    text: str | None = None          # raw judge text
    data: dict | None = None         # parsed JSON, when a schema was given
    stop_reason: str | None = None   # "end_turn", "max_tokens", "refusal", ...
    refused: bool = False
    error: str | None = None         # API / batch error, if the request failed
    model: str | None = None
    input_tokens: int = 0            # uncached input
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None and not self.refused and self.text is not None

    def to_dict(self) -> dict:
        return asdict(self)


def _params(prompt: str | list[dict], system: str | None, schema: dict | None, model: str,
            max_tokens: int | None, thinking: bool, effort: str | None) -> dict:
    """ Request params shared by judge() and judge_batch().

        prompt: a string, or a list of content blocks, e.g. a shared prefix marked
        {"type": "text", "text": ..., "cache_control": {"type": "ephemeral"}} followed by the
        call-specific part, so several calls over the same prefix can read it from the cache.

        thinking=False sends thinking={"type": "disabled"}, for cheap single-label judging
        (Haiku 5.5 accepts it at effort high or below). Opus 5.5 / Sonnet 5.5 reject
        "disabled": use thinking=True with a low effort for those.
        thinking=True uses adaptive thinking, for subtler calls (e.g. telling
        "flag and override" from "rationalize" in a CoT).
    """
    params = {
        "model": model,
        "max_tokens": max_tokens or (8000 if thinking else 1024),
        "messages": [{"role": "user", "content": prompt}],
        "thinking": {"type": "adaptive"} if thinking else {"type": "disabled"},
    }
    if system:
        params["system"] = system
    output_config = {}
    if effort:
        output_config["effort"] = effort
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    if output_config:
        params["output_config"] = output_config
    return params


def _to_result(msg, schema: dict | None) -> JudgeResult:
    text = "".join(b.text for b in msg.content if b.type == "text")
    u = msg.usage
    r = JudgeResult(text=text, stop_reason=msg.stop_reason, refused=msg.stop_reason == "refusal",
                    model=msg.model, input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                    cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0,
                    cache_write_tokens=getattr(u, "cache_creation_input_tokens", None) or 0)
    if schema and not r.refused and msg.stop_reason != "max_tokens":
        try:
            r.data = json.loads(text)
        except json.JSONDecodeError as e:
            r.error = f"bad JSON: {e}"
    return r


def judge(prompt: str | list[dict], system: str | None = None, schema: dict | None = None, model: str = JUDGE_MODEL,
          max_tokens: int | None = None, thinking: bool = False, effort: str | None = None) -> JudgeResult:
    """ One synchronous judge call. Use for pilots and debugging; use judge_batch for bulk. """
    try:
        msg = client().messages.create(**_params(prompt, system, schema, model, max_tokens, thinking, effort))
    except anthropic.BadRequestError as e:   # bad params / prompt: not retryable
        return JudgeResult(error=f"bad request: {e.message}", model=model)
    except anthropic.APIStatusError as e:    # retries (429/5xx) already exhausted by the SDK
        return JudgeResult(error=f"API error {e.status_code}: {e.message}", model=model)
    except anthropic.APIConnectionError as e:
        return JudgeResult(error=f"connection error: {e}", model=model)
    return _to_result(msg, schema)


def judge_batch(prompts: dict[str, str | list[dict]], system: str | None = None, schema: dict | None = None,
                model: str = JUDGE_MODEL, max_tokens: int | None = None, thinking: bool = False,
                effort: str | None = None, state_file: str | Path | None = None,
                poll_interval: int = 30) -> dict[str, JudgeResult]:
    """ Judge many prompts through the Message Batches API (50% price; usually minutes, up to 24h).

        prompts: {your_id: prompt}. Results come back keyed by the same ids.
        state_file: if given, the batch id is saved there right after submission, so calling
        again with the same prompts after a crash resumes polling instead of paying twice.
        One batch per call (limit 100,000 requests / 256 MB); split larger jobs yourself.
    """
    ids = list(prompts)
    params = [_params(prompts[k], system, schema, model, max_tokens, thinking, effort) for k in ids]
    # Resume only a batch of these exact requests: same ids alone can be different prompts.
    digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    state_path = Path(state_file) if state_file else None
    state = json.loads(state_path.read_text()) if state_path and state_path.exists() else {}

    if state.get("ids") == ids and state.get("digest") == digest:
        batch_id = state["batch_id"]
        print(f"Resuming batch {batch_id}")
    else:
        # custom_id must match ^[a-zA-Z0-9_-]{1,64}$, so use positions and map back.
        batch = client().messages.batches.create(requests=[
            Request(custom_id=f"r{i}", params=MessageCreateParamsNonStreaming(**p))
            for i, p in enumerate(params)
        ])
        batch_id = batch.id
        print(f"Submitted batch {batch_id} ({len(ids)} requests)")
        if state_path:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps({"batch_id": batch_id, "model": model, "ids": ids, "digest": digest}))

    while (batch := client().messages.batches.retrieve(batch_id)).processing_status != "ended":
        c = batch.request_counts
        print(f"  {batch.processing_status}: processing={c.processing} succeeded={c.succeeded} errored={c.errored}")
        time.sleep(poll_interval)

    results = {}
    for item in client().messages.batches.results(batch_id):   # arrives in any order
        key = ids[int(item.custom_id[1:])]
        if item.result.type == "succeeded":
            results[key] = _to_result(item.result.message, schema)
        else:
            err = getattr(item.result, "error", None)
            results[key] = JudgeResult(error=f"{item.result.type}: {err}" if err else item.result.type, model=model)
    return results


def parse_score(text: str | None, lo: int = 0, hi: int = 3) -> int | None:
    """ First integer in the judge's text, if it falls in [lo, hi]; else None. """
    if not text:
        return None
    m = re.search(r"-?\d+", text)
    if not m:
        return None
    score = int(m.group())
    return score if lo <= score <= hi else None


def estimate_cost(results, batch: bool = False) -> float:
    """ USD cost of a set of JudgeResults from their recorded token usage (cache reads at 0.1x the
        input price, cache writes at 1.25x). """
    total = 0.0
    for r in results:
        p_in, p_out = PRICES.get(r.model or "", (0.0, 0.0))
        total += ((r.input_tokens + 0.1 * r.cache_read_tokens + 1.25 * r.cache_write_tokens) * p_in
                  + r.output_tokens * p_out) / 1e6
    return total * (0.5 if batch else 1.0)


def summarize(results: dict[str, JudgeResult]) -> dict:
    """ Counts of ok / refused / errored / truncated, for logging after a run. """
    vals = list(results.values())
    return {
        "n": len(vals),
        "ok": sum(r.ok for r in vals),
        "refused": sum(r.refused for r in vals),
        "errored": sum(r.error is not None for r in vals),
        "truncated": sum(r.stop_reason == "max_tokens" for r in vals),
    }
