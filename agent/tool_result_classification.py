"""Compatibility surface for tool result classification helpers.

Upstream moved the shared helpers into :mod:`tools.results` and the effect policy
into :mod:`session_rules.recovery`. Maintained callers and tests still import the
historical module path, so keep forwarding here. The typed non-success predicate
remains fork-owned API (GXTD-728).
"""

from __future__ import annotations

import json
from typing import Any

from session_rules.recovery import NO_EFFECT_TOOL_NAMES, tool_may_have_side_effect
from tools.results import (  # noqa: F401  (re-exported for maintained importers)
    FILE_MUTATING_TOOL_NAMES,
    GUARDRAIL_REFUSAL_KEY,
    file_mutation_result_landed,
    has_failure_marker,
    is_guardrail_refusal,
    is_rate_limited,
    shape_failure_error,
)


def typed_tool_non_success(result: Any) -> bool:
    """Recognize terminal non-success before progress accounting.

    Tool-loop guidance can follow the leading JSON object. Unknown effects remain
    effect-capable; this predicate must never grant safe replay or rollback.
    """
    data = result
    if isinstance(result, str):
        try:
            data, _ = json.JSONDecoder().raw_decode(result.lstrip())
        except (ValueError, RecursionError):
            return False
    if not isinstance(data, dict) or data.get("guardrail_refusal") is True:
        return False
    status = data.get("status")
    return isinstance(status, str) and status in {"denied", "blocked", "failed", "unknown"}
