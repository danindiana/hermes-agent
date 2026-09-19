"""Tests for `/goal` in single-query (`-q`/`-Q`) automation mode.

Covers two layers:

1. ``hermes_cli.goals.run_cli_goal_loop`` — the synchronous, one-shot-process goal loop driver
   (callback-injected, no live model), following the same pattern as
   ``tests/hermes_cli/test_kanban_goal_mode.py``'s ``_patch_judge`` helper.
2. ``cli._looks_like_goal_command`` / ``cli._run_cli_goal_command_q`` — the single-query
   detection + wiring, reproducing and closing the "zero judge log lines" symptom confirmed live
   in session_1789857956 (a real ``hermes chat -q "/goal ..." --format stream-json`` run that
   silently sent the text as a plain chat message).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import goals
from hermes_cli.goal_command import GoalCommandResult


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so SessionDB.state_meta writes stay hermetic (same fixture shape as
    test_cli_goal_interrupt.py)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _patch_judge(monkeypatch, verdicts):
    """Make judge_goal return a scripted sequence of verdicts (5-tuple contract)."""
    seq = list(verdicts)

    def _fake_judge(goal, response, subgoals=None, background_processes=None, **_kw):
        v = seq.pop(0) if seq else "done"
        return v, f"scripted:{v}", False, None, False

    monkeypatch.setattr(goals, "judge_goal", _fake_judge)


# ──────────────────────────────────────────────────────────────────────
# run_cli_goal_loop
# ──────────────────────────────────────────────────────────────────────


class TestRunCliGoalLoop:
    def test_drives_to_done(self, hermes_home, monkeypatch):
        sid = f"sid-loop-done-{uuid.uuid4().hex}"
        mgr = goals.GoalManager(session_id=sid, default_max_turns=10)
        mgr.set("build a thing")
        initial = GoalCommandResult("started", prompt="kick it off", kickoff=True)

        _patch_judge(monkeypatch, ["continue", "done"])
        calls = []

        def run_turn(prompt):
            calls.append(prompt)
            return {"final_response": f"did work for: {prompt}", "completed": True}

        result = goals.run_cli_goal_loop(mgr=mgr, initial_result=initial, run_turn=run_turn)
        assert result["outcome"] == "done"
        assert len(calls) == 2  # kickoff turn + one continuation
        assert mgr.state.status == "done"

    def test_pauses_on_interrupted_turn(self, hermes_home, monkeypatch):
        sid = f"sid-loop-interrupt-{uuid.uuid4().hex}"
        mgr = goals.GoalManager(session_id=sid, default_max_turns=10)
        mgr.set("build a thing")
        initial = GoalCommandResult("started", prompt="kick it off", kickoff=True)
        _patch_judge(monkeypatch, ["done"])  # must never be consulted

        result = goals.run_cli_goal_loop(
            mgr=mgr, initial_result=initial, run_turn=lambda p: {"interrupted": True})
        assert result["outcome"] == "paused"
        assert mgr.state.status == "paused"

    def test_stops_on_empty_response(self, hermes_home, monkeypatch):
        sid = f"sid-loop-empty-{uuid.uuid4().hex}"
        mgr = goals.GoalManager(session_id=sid, default_max_turns=10)
        mgr.set("build a thing")
        initial = GoalCommandResult("started", prompt="kick it off", kickoff=True)
        _patch_judge(monkeypatch, ["done"])  # must never be consulted

        result = goals.run_cli_goal_loop(
            mgr=mgr, initial_result=initial, run_turn=lambda p: {"final_response": "   "})
        assert result["outcome"] == "stopped"
        assert result["reason"] == "empty response"
        # judge must not have run: state stays active (no verdict recorded)
        assert mgr.state.status == "active"

    def test_respects_turn_budget(self, hermes_home, monkeypatch):
        sid = f"sid-loop-budget-{uuid.uuid4().hex}"
        mgr = goals.GoalManager(session_id=sid, default_max_turns=2)
        mgr.set("build a thing", max_turns=2)
        initial = GoalCommandResult("started", prompt="kick it off", kickoff=True)
        _patch_judge(monkeypatch, ["continue", "continue", "continue"])
        calls = []

        result = goals.run_cli_goal_loop(
            mgr=mgr, initial_result=initial,
            run_turn=lambda p: calls.append(p) or {"final_response": "still working"})
        assert mgr.state.status == "paused"
        assert len(calls) == 2  # budget is 2 turns

    def test_no_kickoff_prompt_is_a_noop(self, hermes_home):
        sid = f"sid-loop-nokick-{uuid.uuid4().hex}"
        mgr = goals.GoalManager(session_id=sid)
        initial = GoalCommandResult("No active goal.", prompt=None, kickoff=False)
        calls = []
        result = goals.run_cli_goal_loop(mgr=mgr, initial_result=initial, run_turn=lambda p: calls.append(p))
        assert result["outcome"] == "no_kickoff"
        assert calls == []


# ──────────────────────────────────────────────────────────────────────
# cli._looks_like_goal_command
# ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text,expected", [
    ("/goal fix the bug", True),
    ("/goal", True),
    ("/GOAL status", True),
    ("/goals", False),
    ("hello /goal", False),
    ("", False),
    (None, False),
])
def test_looks_like_goal_command(text, expected):
    import cli
    assert cli._looks_like_goal_command(text) is expected


# ──────────────────────────────────────────────────────────────────────
# cli._run_cli_goal_command_q
# ──────────────────────────────────────────────────────────────────────


def _make_cli_stub(session_id: str):
    from cli import HermesCLI

    stub = HermesCLI.__new__(HermesCLI)
    stub.conversation_history = []
    stub.session_id = session_id
    stub.agent = MagicMock()
    stub.agent.session_id = session_id
    return stub


class TestRunCliGoalCommandQ:
    def test_non_goal_query_returns_none(self, hermes_home):
        import cli
        stub = _make_cli_stub(f"sid-{uuid.uuid4().hex}")
        assert cli._run_cli_goal_command_q(stub, "hello there", chat_mode=False) is None

    def test_kanban_goal_mode_env_bypasses_new_path(self, hermes_home, monkeypatch):
        """Regression guard: a Kanban --goal card's own loop must stay authoritative — the new
        single-query goal path must not fire when HERMES_KANBAN_GOAL_MODE=1."""
        import cli
        monkeypatch.setenv("HERMES_KANBAN_GOAL_MODE", "1")
        stub = _make_cli_stub(f"sid-{uuid.uuid4().hex}")
        assert cli._run_cli_goal_command_q(stub, "/goal fix the bug", chat_mode=False) is None

    def test_status_with_no_active_goal_runs_no_loop(self, hermes_home):
        import cli
        stub = _make_cli_stub(f"sid-{uuid.uuid4().hex}")
        with patch("hermes_cli.goals.run_cli_goal_loop") as run_loop:
            result = cli._run_cli_goal_command_q(stub, "/goal status", chat_mode=False)
        run_loop.assert_not_called()
        assert result is not None
        assert result["completed"] is True

    def test_quiet_mode_drives_judge_end_to_end(self, hermes_home, monkeypatch):
        """Directly reproduces and closes the session_1789857956 symptom: a `/goal <task>` query
        in quiet/-q mode must invoke the real judge (via GoalManager.evaluate_after_turn), not
        silently degrade to a single plain chat turn with zero judge calls."""
        import cli
        sid = f"sid-{uuid.uuid4().hex}"
        stub = _make_cli_stub(sid)

        judge_calls = []

        def _fake_judge(goal, response, subgoals=None, background_processes=None, **_kw):
            judge_calls.append(response)
            return "done", "task complete", False, None, False

        def _fake_run_conversation(*, user_message, conversation_history, **kwargs):
            return {"final_response": f"did: {user_message}", "completed": True, "messages": conversation_history}

        stub.agent.run_conversation.side_effect = _fake_run_conversation

        with patch("hermes_cli.goals.judge_goal", _fake_judge):
            result = cli._run_cli_goal_command_q(
                stub, "/goal write a haiku about autumn", chat_mode=False)

        assert result is not None
        assert len(judge_calls) == 1  # the judge WAS invoked — the bug is fixed
        assert stub.agent.run_conversation.call_count == 1  # kickoff turn only (judge said done)
