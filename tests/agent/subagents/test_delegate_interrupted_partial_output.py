"""Invariant: a child stopped mid-work reports what it HAD so far. The loop's ``final_response`` for an
interrupted turn is the placeholder ``"Operation interrupted."`` (also appended as the closing assistant row);
the parent-visible entry must carry the child's last real assistant text as ``summary`` and keep the
placeholder as ``error`` — never a partial result that reads as an empty stop. See #114456.
"""
from types import SimpleNamespace

import pytest

from agent.subagents.child_run import _SchemaOutcome, _build_result_entry


def test_interrupted_child_entry_carries_its_partial_output():
    messages = [
        {"role": "user", "content": "kickoff"},
        {"role": "assistant", "content": [{"type": "text", "text": "Audited 3 of 7 modules; two findings so far."}],
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "[Command interrupted]"},
        {"role": "assistant", "content": "Operation interrupted."},
    ]
    result = {"final_response": "Operation interrupted.", "messages": messages, "api_calls": 2,
              "completed": False, "interrupted": True}
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")

    entry = _build_result_entry(child, result, 0, 12.5, _SchemaOutcome(None, None, [], 0))

    assert entry["status"] == entry["exit_reason"] == "interrupted"
    assert entry["summary"] == "Audited 3 of 7 modules; two findings so far."
    assert entry["error"] == "Operation interrupted."


def test_a_continue_stopped_before_its_turn_does_not_report_the_earlier_answer():
    """A continued child stopped before its turn started returns its saved transcript untouched; the answer
    in it belongs to the earlier run, so it must not come back as this continue's summary."""
    from agent.turn_facade_lease import _lease_not_acquired_result
    history = [{"role": "user", "content": "first task"}, {"role": "assistant", "content": "first answer"}]
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=0, session_completion_tokens=0, _delegate_role="leaf",
                            _delegate_continue_history=history, _interrupt_requested=True,
                            _hard_interrupt_requested=None, _interrupt_message=None, clear_interrupt=lambda: None)
    result = _lease_not_acquired_result(child, "child-session", history, waited=False)

    entry = _build_result_entry(child, result, 0, 0.03, _SchemaOutcome(None, None, [], 0))

    assert entry["status"] == "interrupted" and entry["api_calls"] == 0
    assert "first answer" not in entry["summary"], entry
    assert entry["summary"] == "Stopped before this turn started. Your message was not processed."

    # Compaction changed the saved prefix. Only the continuation can supply partial text.
    result["messages"] = [history[1], {"role": "user", "content": "continue"}]
    result["current_turn_user_idx"] = 1
    result["final_response"] = "Operation interrupted."

    def summary():
        return _build_result_entry(child, result, 0, 0.03, _SchemaOutcome(None, None, [], 0))["summary"]

    assert summary() == "Operation interrupted."
    result["messages"].append({"role": "assistant", "content": "new partial"})
    assert summary() == "new partial"
    del result["current_turn_user_idx"]
    assert summary() == "Operation interrupted."

@pytest.mark.parametrize("reason,completed,outcome,status", [
    ("guardrail_halt", True, "guard_halted", "failed"),
    ("max_iterations", False, "budget_exhausted", "completed"),
    ("interrupted", False, "interrupted", "interrupted"),
    ("completed", True, "unassessed", "completed"),
])
def test_child_completion_preserves_typed_task_outcome(reason, completed, outcome, status):
    child = SimpleNamespace(model="fixture", session_estimated_cost_usd=0.0)
    result = {"final_response": "Partial artifact: fixture.py; not qualified.",
              "messages": [], "completed": completed, "turn_exit_reason": reason,
              "interrupted": reason == "interrupted"}
    if reason == "guardrail_halt":
        result["guardrail"] = {"code": "loop_execute_code_cap", "count": 8}
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["status"] == status
    assert entry["task_outcome"] == outcome
    assert entry["turn_exit_reason"] == reason
    assert entry["summary"] == result["final_response"]
    if reason == "guardrail_halt":
        assert entry["exit_reason"] == "error"
        assert entry["failure_reason"] == "guardrail_halt"
        assert entry["guardrail"] == result["guardrail"]
    if reason == "max_iterations":
        assert entry["truncated"] is True
