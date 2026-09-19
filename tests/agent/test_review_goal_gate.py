"""``run_agent._review_should_defer`` gains a second, goal/loop-aware deferral condition,
independent of ``defer_mode`` and of ``review_targets_managed_local`` (which only recognizes the
llama-server Hermes itself supervises — not a self-hosted-but-unmanaged local backend like a plain
Ollama daemon, the common case this fix actually targets).

Covers:
- unchanged ``defer: auto`` + managed-local behavior (non-regression)
- unchanged "nothing active, defer: never" behavior (non-regression)
- NEW: defers when a /goal or /loop is active AND the review shares the live turn's endpoint
- NEW: does not defer when nothing is active, even if endpoints are shared
- ``_goal_or_loop_active`` / ``review_shares_endpoint_with_live_turn`` fail open (False) on error
"""

from __future__ import annotations

import types

import pytest

import run_agent
from agent import review_idle_queue as riq


class _FakeAgent:
    def __init__(self, session_id="sess-x", base_url="http://localhost:11434/v1"):
        self.session_id = session_id
        self._base_url = base_url

    def _current_main_runtime(self):
        return {"base_url": self._base_url}


# ── _review_should_defer: non-regression ────────────────────────────


def test_defers_under_auto_and_managed_local_regardless_of_goal(monkeypatch):
    monkeypatch.setattr(riq, "defer_mode", lambda cfg: "auto")
    monkeypatch.setattr(riq, "review_targets_managed_local", lambda a, cfg: True)
    monkeypatch.setattr(riq, "review_shares_endpoint_with_live_turn", lambda a, cfg: False)
    assert run_agent._review_should_defer(_FakeAgent(), {}) is True


def test_does_not_defer_when_nothing_active_and_defer_never(monkeypatch):
    monkeypatch.setattr(riq, "defer_mode", lambda cfg: "never")
    monkeypatch.setattr(riq, "review_targets_managed_local", lambda a, cfg: False)
    monkeypatch.setattr(riq, "review_shares_endpoint_with_live_turn", lambda a, cfg: False)
    assert run_agent._review_should_defer(_FakeAgent(), {}) is False


# ── _review_should_defer: new goal/loop-aware condition ─────────────


def test_defers_when_goal_active_and_endpoint_shared_even_under_defer_never(monkeypatch):
    monkeypatch.setattr(riq, "defer_mode", lambda cfg: "never")
    monkeypatch.setattr(riq, "review_targets_managed_local", lambda a, cfg: False)
    monkeypatch.setattr(riq, "review_shares_endpoint_with_live_turn", lambda a, cfg: True)
    monkeypatch.setattr(run_agent, "_goal_or_loop_active", lambda agent: True)
    assert run_agent._review_should_defer(_FakeAgent(), {}) is True


def test_does_not_defer_when_endpoint_shared_but_nothing_active(monkeypatch):
    monkeypatch.setattr(riq, "defer_mode", lambda cfg: "never")
    monkeypatch.setattr(riq, "review_targets_managed_local", lambda a, cfg: False)
    monkeypatch.setattr(riq, "review_shares_endpoint_with_live_turn", lambda a, cfg: True)
    monkeypatch.setattr(run_agent, "_goal_or_loop_active", lambda agent: False)
    assert run_agent._review_should_defer(_FakeAgent(), {}) is False


def test_does_not_defer_when_goal_active_but_endpoints_differ(monkeypatch):
    """Goal activity alone isn't enough — only matters if the review would actually contend for
    the SAME endpoint the live turn uses (e.g. a review routed to a different, cloud model)."""
    monkeypatch.setattr(riq, "defer_mode", lambda cfg: "never")
    monkeypatch.setattr(riq, "review_targets_managed_local", lambda a, cfg: False)
    monkeypatch.setattr(riq, "review_shares_endpoint_with_live_turn", lambda a, cfg: False)
    monkeypatch.setattr(run_agent, "_goal_or_loop_active", lambda agent: True)
    assert run_agent._review_should_defer(_FakeAgent(), {}) is False


# ── _goal_or_loop_active ──────────────────────────────────────────


def test_goal_or_loop_active_true_for_active_goal(monkeypatch):
    fake_state = types.SimpleNamespace(status="active")
    monkeypatch.setattr("hermes_cli.goals.load_goal", lambda sid: fake_state)
    monkeypatch.setattr("hermes_cli.loops.load_loop", lambda sid: None)
    assert run_agent._goal_or_loop_active(_FakeAgent(session_id="sid-1")) is True


def test_goal_or_loop_active_true_for_active_loop(monkeypatch):
    monkeypatch.setattr("hermes_cli.goals.load_goal", lambda sid: None)
    fake_loop = types.SimpleNamespace(status="active")
    monkeypatch.setattr("hermes_cli.loops.load_loop", lambda sid: fake_loop)
    assert run_agent._goal_or_loop_active(_FakeAgent(session_id="sid-2")) is True


def test_goal_or_loop_active_false_when_nothing_active(monkeypatch):
    monkeypatch.setattr("hermes_cli.goals.load_goal", lambda sid: None)
    monkeypatch.setattr("hermes_cli.loops.load_loop", lambda sid: None)
    assert run_agent._goal_or_loop_active(_FakeAgent(session_id="sid-3")) is False


def test_goal_or_loop_active_false_without_session_id():
    assert run_agent._goal_or_loop_active(_FakeAgent(session_id="")) is False


def test_goal_or_loop_active_fails_open_on_exception(monkeypatch):
    def _raise(sid):
        raise RuntimeError("db unavailable")
    monkeypatch.setattr("hermes_cli.goals.load_goal", _raise)
    monkeypatch.setattr("hermes_cli.loops.load_loop", _raise)
    assert run_agent._goal_or_loop_active(_FakeAgent(session_id="sid-4")) is False


# ── review_shares_endpoint_with_live_turn ────────────────────────────


def test_shares_endpoint_true_for_same_local_base_url(monkeypatch):
    monkeypatch.setattr(
        "agent.background_review._resolve_review_runtime",
        lambda agent, cfg: {"base_url": "http://localhost:11434/v1"},
    )
    agent = _FakeAgent(base_url="http://localhost:11434/v1")
    assert riq.review_shares_endpoint_with_live_turn(agent, {}) is True


def test_shares_endpoint_false_for_different_hosts(monkeypatch):
    monkeypatch.setattr(
        "agent.background_review._resolve_review_runtime",
        lambda agent, cfg: {"base_url": "https://api.anthropic.com"},
    )
    agent = _FakeAgent(base_url="http://localhost:11434/v1")
    assert riq.review_shares_endpoint_with_live_turn(agent, {}) is False


def test_shares_endpoint_false_for_shared_but_remote_host(monkeypatch):
    """Same endpoint, but not local — no GPU contention story applies (e.g. two calls routed to
    the same cloud provider don't compete for the operator's own hardware)."""
    monkeypatch.setattr(
        "agent.background_review._resolve_review_runtime",
        lambda agent, cfg: {"base_url": "https://api.example.com/v1"},
    )
    agent = _FakeAgent(base_url="https://api.example.com/v1")
    assert riq.review_shares_endpoint_with_live_turn(agent, {}) is False


def test_shares_endpoint_fails_open_on_exception(monkeypatch):
    def _raise(agent, cfg):
        raise RuntimeError("boom")
    monkeypatch.setattr("agent.background_review._resolve_review_runtime", _raise)
    assert riq.review_shares_endpoint_with_live_turn(_FakeAgent(), {}) is False
