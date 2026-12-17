"""
llm_gateway.py -- the one way the pipeline asks the model for a structured answer.

Every stage that needs JSON from the model goes through call_json(). It owns the failure handling so no stage has to, and
no stage can invent a default:

  * the reply is constrained by a JSON schema, and the schema must cap every array (maxItems) and string (maxLength) --
    a reply that can grow without bound is a reply that can run away (we hit exactly that: replies that listed hundreds
    of items overran the token limit and were cut off mid-JSON);
  * a short timeout per attempt, and a small fixed number of attempts, each at a DIFFERENT temperature -- a runaway at
    temperature 0 repeats exactly, so an identical retry is pointless;
  * retries are written to the turn ledger (status "retried");
  * when the attempts are used up the call raises StageFailure. It never returns a default.
"""
from __future__ import annotations

import json
import time

import requests

from ragcore.core import config
from ragcore.core import turn_ledger

TEMPERATURES = (0.0, 0.4, 0.8)   # one per attempt
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_TOKENS = 400


def unbounded_parts(schema: dict, path: str = "$") -> list[str]:
    """Places in a JSON schema where a reply could grow without limit: arrays with no maxItems, strings with no
    maxLength or enum. An empty list means the schema is bounded."""
    found = []
    if not isinstance(schema, dict):
        return found
    kinds = schema.get("type")
    kinds = kinds if isinstance(kinds, list) else [kinds]
    if "array" in kinds and "maxItems" not in schema:
        found.append(f"{path}: array without maxItems")
    if "string" in kinds and "maxLength" not in schema and "enum" not in schema:
        found.append(f"{path}: string without maxLength")
    for name, sub in (schema.get("properties") or {}).items():
        found += unbounded_parts(sub, f"{path}.{name}")
    if isinstance(schema.get("items"), dict):
        found += unbounded_parts(schema["items"], f"{path}[]")
    return found


def call_json(stage: str, system: str, user: str, schema: dict, *, max_tokens: int = DEFAULT_MAX_TOKENS,
              timeout: int = DEFAULT_TIMEOUT, attempts: int = len(TEMPERATURES), validate=None) -> dict:
    """Ask the model for one JSON object matching `schema`. Returns the parsed object. Raises turn_ledger.StageFailure
    when no attempt produced a valid object -- there is no default. `validate(obj)` may raise ValueError to reject a
    structurally valid but unacceptable reply (it counts as a failed attempt)."""
    loose = unbounded_parts(schema)
    if loose:
        raise StageSchemaError(stage, loose)
    url = config.LLM_BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {config.LLM_API_KEY}"}
    last: BaseException | None = None
    for attempt in range(min(attempts, len(TEMPERATURES))):
        payload = {
            "model": config.LLM_MODEL, "temperature": TEMPERATURES[attempt], "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {"name": stage[:40], "schema": schema, "strict": True}},
        }
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=timeout)
            r.raise_for_status()
            obj = json.loads(r.json()["choices"][0]["message"]["content"])
            if not isinstance(obj, dict):
                raise ValueError("reply is not a JSON object")
            if validate is not None:
                validate(obj)
            if attempt:
                turn_ledger.record(stage, turn_ledger.RETRIED, f"{stage} needed {attempt + 1} attempts")
            return obj
        except Exception as exc:  # noqa: BLE001 -- every outcome here is either a return above or a raise below
            last = exc
            turn_ledger.record(stage, turn_ledger.RETRIED, f"attempt {attempt + 1} failed: {type(exc).__name__}")
            if attempt + 1 < min(attempts, len(TEMPERATURES)):
                time.sleep(1.0 * (attempt + 1))
    raise turn_ledger.StageFailure(stage, f"the model did not return a usable reply after {min(attempts, len(TEMPERATURES))} attempts "
                                   f"({type(last).__name__})", retryable=True, cause=last)


class StageSchemaError(ValueError):
    """A schema was given that lets a reply grow without bound. Raised at call time so it is caught in development."""

    def __init__(self, stage: str, problems: list[str]):
        super().__init__(f"{stage}: schema is unbounded -- " + "; ".join(problems))
        self.stage, self.problems = stage, problems
