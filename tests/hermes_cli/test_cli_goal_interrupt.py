"""Tests for CLI goal-continuation interrupt handling.

Covers:
- Ctrl+C during a /goal turn auto-pauses the goal (no more continuations).
- Empty/whitespace-only responses skip the judge (no phantom continuations).
- Clean response without interrupt still drives the judge + enqueues.

These tests exercise ``_maybe_continue_goal_after_turn`` directly on a
minimal ``HermesCLI`` stub (pattern used elsewhere in tests/cli).
"""

from __future__ import annotations

import queue
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so SessionDB.state_meta writes stay hermetic."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    # Bust the goal module's DB cache so it re-resolves HERMES_HOME each test.
    from hermes_cli import goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _make_cli_with_goal(session_id: str, goal_text: str = "build a thing"):
    """Build a minimal HermesCLI stub with an active goal wired in."""
    from cli import HermesCLI
    from hermes_cli.goals import GoalManager

    cli = HermesCLI.__new__(HermesCLI)
    # State the hook + helpers touch directly.
    cli._pending_input = queue.Queue()
    cli._last_turn_interrupted = False
    cli.conversation_history = []
    # `_get_goal_manager()` reads `self.session_id` directly, not
    # `self.agent.session_id`. Match the production lookup.
    cli.session_id = session_id
    cli.agent = MagicMock()
    cli.agent.session_id = session_id

    mgr = GoalManager(session_id=session_id, default_max_turns=5)
    mgr.set(goal_text)
    cli._goal_manager = mgr
    return cli, mgr


# ──────────────────────────────────────────────────────────────────────
# Tests
# ──────────────────────────────────────────────────────────────────────


class TestInterruptAutoPause:

    def test_interrupted_turn_is_resumable(self, hermes_home):
        """After auto-pause from Ctrl+C, /goal resume puts it back to active."""
        sid = f"sid-resume-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli.conversation_history = [
            {"role": "assistant", "content": "partial"},
        ]
        with patch("hermes_cli.goals.judge_goal"):
            cli._maybe_continue_goal_after_turn()
        assert mgr.state.status == "paused"

        mgr.resume()
        assert mgr.state.status == "active"

    def test_genuine_user_interrupt_still_pauses(self, hermes_home):
        """Non-regression: a real user-issued turn_exit_reason still auto-pauses exactly as
        before — the classifier must not change behavior for the case it was already correct."""
        sid = f"sid-user-interrupt-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_result = {"interrupted": True, "turn_exit_reason": "interrupted_by_user"}
        cli.conversation_history = [{"role": "assistant", "content": "partial"}]
        with patch("hermes_cli.goals.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn()
        judge.assert_not_called()
        assert mgr.state.status == "paused"


class TestSystemAbortRetry:
    """A SYSTEM-issued turn abort (turn-liveness watchdog / session-lease loss / timeout — not
    the user hitting Ctrl+C) must retry the in-flight prompt instead of pausing, bounded by
    DEFAULT_MAX_CONSECUTIVE_SYSTEM_ABORTS."""

    def test_system_abort_retries_same_prompt_without_pausing_or_judging(self, hermes_home):
        sid = f"sid-sysabort-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_result = {
            "interrupted": True,
            "turn_exit_reason": "interrupted_by_system(turn_liveness_watchdog)",
        }
        cli._last_goal_prompt_in_flight = "the prompt that was running"
        cli.conversation_history = [{"role": "assistant", "content": "partial/garbled"}]

        with patch("hermes_cli.goals.judge_goal") as judge:
            cli._maybe_continue_goal_after_turn()

        judge.assert_not_called()
        assert mgr.state.status == "active"
        assert mgr.state.consecutive_system_aborts == 1
        assert not cli._pending_input.empty()
        assert cli._pending_input.get_nowait() == "the prompt that was running"

    def test_repeated_system_aborts_cap_out_and_pause(self, hermes_home):
        sid = f"sid-sysabort-cap-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_result = {
            "interrupted": True,
            "turn_exit_reason": "interrupted_during_api_call(session_lease_lost)",
        }
        cli._last_goal_prompt_in_flight = "retry me"
        cli.conversation_history = [{"role": "assistant", "content": "partial"}]

        from hermes_cli.goals import DEFAULT_MAX_CONSECUTIVE_SYSTEM_ABORTS

        with patch("hermes_cli.goals.judge_goal") as judge:
            for _ in range(DEFAULT_MAX_CONSECUTIVE_SYSTEM_ABORTS):
                # Simulate the REPL draining the retried prompt (as the "next turn") before the
                # hook fires again — otherwise the hook's own real-message-pending guard would
                # defer every call after the first, since the retried prompt still sits queued.
                while not cli._pending_input.empty():
                    cli._pending_input.get_nowait()
                cli._maybe_continue_goal_after_turn()

        judge.assert_not_called()
        assert mgr.state.status == "paused"
        assert mgr.state.consecutive_system_aborts == DEFAULT_MAX_CONSECUTIVE_SYSTEM_ABORTS

    def test_successful_turn_resets_system_abort_counter(self, hermes_home):
        sid = f"sid-sysabort-reset-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = True
        cli._last_turn_result = {
            "interrupted": True,
            "turn_exit_reason": "interrupted_by_system(turn_liveness_watchdog)",
        }
        cli._last_goal_prompt_in_flight = "retry me"
        cli.conversation_history = [{"role": "assistant", "content": "partial"}]
        with patch("hermes_cli.goals.judge_goal"):
            cli._maybe_continue_goal_after_turn()
        assert mgr.state.consecutive_system_aborts == 1

        # Simulate the REPL draining the retried prompt (the "next turn") before the hook fires
        # again — otherwise the still-queued retry prompt would look like a pending real user
        # message and the hook would defer instead of judging.
        while not cli._pending_input.empty():
            cli._pending_input.get_nowait()

        # A clean, non-interrupted turn reaches the judge and must reset the counter.
        cli._last_turn_interrupted = False
        cli.conversation_history = [{"role": "assistant", "content": "real progress made"}]
        with patch(
            "hermes_cli.goals.judge_goal",
            return_value=("continue", "keep going", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()
        assert mgr.state.consecutive_system_aborts == 0




class TestHealthyTurnStillRuns:
    def test_clean_response_enqueues_continuation_when_judge_says_continue(
        self, hermes_home,
    ):
        """Sanity check: the hook still works in the happy path."""
        sid = f"sid-healthy-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = False
        cli.conversation_history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "did some work, more to do"},
        ]

        # Force the judge to say "continue" without touching the network.
        with patch(
            "hermes_cli.goals.judge_goal",
            return_value=("continue", "needs more steps", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        # Continuation prompt must be queued.
        assert not cli._pending_input.empty()
        queued = cli._pending_input.get_nowait()
        assert "Continuing toward your standing goal" in queued
        assert mgr.state.status == "active"

    def test_clean_response_marks_done_when_judge_says_done(self, hermes_home):
        sid = f"sid-done-{uuid.uuid4().hex}"
        cli, mgr = _make_cli_with_goal(sid)
        cli._last_turn_interrupted = False
        cli.conversation_history = [
            {"role": "assistant", "content": "all finished, here's the result"},
        ]

        with patch(
            "hermes_cli.goals.judge_goal",
            return_value=("done", "goal satisfied", False, None, False),
        ):
            cli._maybe_continue_goal_after_turn()

        assert cli._pending_input.empty()
        assert mgr.state.status == "done"


class TestInterruptFlagLifecycle:
    def test_chat_resets_flag_at_entry(self, hermes_home):
        """chat() must reset _last_turn_interrupted at the top of each turn.

        This guards against stale flag state: if turn N was interrupted and
        turn N+1 runs clean, the hook must not see True from N.
        """
        # We can't run chat() end-to-end here, but we can assert the reset
        # is the first thing after the secret-capture registration by
        # inspecting the source shape.
        from cli import HermesCLI
        import inspect

        src = inspect.getsource(HermesCLI.chat)
        # Look for an explicit reset near the top of chat().
        head = src.split("if not self._ensure_runtime_credentials", 1)[0]
        assert "self._last_turn_interrupted = False" in head, (
            "chat() must reset _last_turn_interrupted before run_conversation "
            "runs — otherwise a prior turn's interrupt state leaks into the "
            "next turn's goal hook decision."
        )
