"""Tests for the context-budget guard and its tier-escalation ladder.

Covers route_dispatch._context_budget_decision (the decision-time guard that,
when a routed tier is projected to overflow its context window, escalates up the
precedence ladder to the first higher tier that fits and only forces premium
passthrough when none can) plus its helpers, and orchestrator._premium_usage_callback
(which teaches the guard the real premium size after a passthrough completes).
Trip points are derived independently from the documented contract
(ceiling = context_window - output_reserve - safety_margin, safety_margin=4096).
The context-budget store is a module global, cleared per test.
"""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

import pytest

from ai_calls_router.accounting import metrics
from ai_calls_router.proxy import orchestrator, route_dispatch
from ai_calls_router.routing import context_budget
from ai_calls_router.routing import decide as routing

_GROUP = "claude_code"


@pytest.fixture(autouse=True)
def _clear_store() -> None:
    """Reset the module-global store around every test for isolation."""
    context_budget._last_context_tokens.clear()
    yield
    context_budget._last_context_tokens.clear()


def _oauth_tier(window: int | None, *, max_tokens: int | None = None) -> dict[str, object]:
    """Build an Anthropic-OAuth tier config with an optional window / max_tokens."""
    cfg: dict[str, object] = {
        "provider": "anthropic",
        "model": "anthropic/claude-sonnet-5",
        "auth": {"mode": "oauth"},
    }
    if window is not None:
        cfg["context_window"] = window
    if max_tokens is not None:
        cfg["max_tokens"] = max_tokens
    return cfg


def _apikey_tier(window: int, *, key_env: str) -> dict[str, object]:
    """Build an api-key tier whose credential resolution depends on key_env."""
    return {
        "provider": "openai",
        "model": "gpt",
        "auth": {"mode": "api_key_env", "key_env": key_env},
        "context_window": window,
    }


def _routes(
    tiers: dict[str, dict[str, object]], *, precedence: list[str] | None = None
) -> dict[str, object]:
    """Build a routes mapping exposing claude_code tiers for escalation lookup."""
    settings: dict[str, object] = {}
    if precedence is not None:
        settings["tier_precedence"] = precedence
    return {"settings": settings, "agents": {_GROUP: {"tiers": tiers}}}


def _decision(
    *,
    tier: str = "fast",
    tier_cfg: dict[str, object] | None = None,
    settings: dict[str, object] | None = None,
) -> route_dispatch.RouteDecision:
    """Return a routable Anthropic-OAuth decision on the given tier."""
    return route_dispatch.RouteDecision(
        body={"model": "claude-opus-4-8"},
        anthropic_body={"model": "claude-opus-4-8", "messages": []},
        requested_model="claude-opus-4-8",
        streaming=False,
        names=["Bash"],
        tier=tier,
        tier_cfg=tier_cfg if tier_cfg is not None else _oauth_tier(200000, max_tokens=8192),
        credential=routing.TierCredential(value="oauth", auth_mode="oauth"),
        settings=settings if settings is not None else {},
        premium_tools=["Edit"],
    )


# --- _reserve_for -----------------------------------------------------------


def test_reserve_for_uses_positive_max_tokens() -> None:
    """A positive max_tokens is the reserve verbatim."""
    assert route_dispatch._reserve_for({"max_tokens": 4096}) == 4096


def test_reserve_for_falls_back_to_default() -> None:
    """A missing or non-positive max_tokens falls back to the default reserve."""
    assert route_dispatch._reserve_for({}) == route_dispatch._DEFAULT_OUTPUT_RESERVE
    assert route_dispatch._reserve_for({"max_tokens": 0}) == route_dispatch._DEFAULT_OUTPUT_RESERVE
    assert route_dispatch._reserve_for({"max_tokens": -5}) == route_dispatch._DEFAULT_OUTPUT_RESERVE


# --- _tier_overflows --------------------------------------------------------


def test_tier_overflows_false_without_positive_window() -> None:
    """No window (or non-positive) disables the guard: never overflows."""
    context_budget.record_context_size("s", 999999, 0)
    assert route_dispatch._tier_overflows({}, "s") is False
    assert route_dispatch._tier_overflows({"context_window": 0}, "s") is False
    assert route_dispatch._tier_overflows({"context_window": -1}, "s") is False


def test_tier_overflows_true_at_ceiling() -> None:
    """last_total == ceiling (200000 - 8192 - 4096 = 187712) trips."""
    context_budget.record_context_size("s", 187712, 0)
    assert (
        route_dispatch._tier_overflows({"context_window": 200000, "max_tokens": 8192}, "s") is True
    )


def test_tier_overflows_false_below_ceiling() -> None:
    """One token under the ceiling does not trip."""
    context_budget.record_context_size("s", 187711, 0)
    assert (
        route_dispatch._tier_overflows({"context_window": 200000, "max_tokens": 8192}, "s") is False
    )


# --- _escalation_ladder -----------------------------------------------------


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        ("fast", ["code", "structured"]),
        ("crud", ["fast", "code", "structured"]),
        ("code", ["structured"]),
        ("structured", []),
        ("premium", []),
        ("unranked", []),
    ],
)
def test_escalation_ladder_default_precedence(current: str, expected: list[str]) -> None:
    """The ladder climbs higher tiers closest-first, excluding premium."""
    assert route_dispatch._escalation_ladder(current, {}) == expected


def test_escalation_ladder_respects_custom_precedence() -> None:
    """A custom precedence drives the ladder; premium is still dropped."""
    settings = {"tier_precedence": ["premium", "code", "fast"]}
    assert route_dispatch._escalation_ladder("fast", settings) == ["code"]


# --- _resolve_candidate -----------------------------------------------------


def test_resolve_candidate_none_for_unconfigured_tier() -> None:
    """An unconfigured candidate tier resolves to None (skipped)."""
    routes = _routes({"fast": _oauth_tier(200000)})
    assert route_dispatch._resolve_candidate(routes, group=_GROUP, tier="nope") is None


def test_resolve_candidate_none_without_credential() -> None:
    """A candidate whose api-key env is absent resolves to None (skipped)."""
    routes = _routes({"code": _apikey_tier(1000000, key_env="ACR_DEFINITELY_MISSING_ENV_XYZ")})
    assert route_dispatch._resolve_candidate(routes, group=_GROUP, tier="code") is None


def test_resolve_candidate_returns_cfg_and_credential() -> None:
    """A configured OAuth candidate resolves to its config plus credential."""
    routes = _routes({"code": _oauth_tier(1000000)})
    result = route_dispatch._resolve_candidate(routes, group=_GROUP, tier="code")
    assert result is not None
    cfg, credential = result
    assert cfg["context_window"] == 1000000
    assert credential.auth_mode == "oauth"


# --- _context_budget_decision -----------------------------------------------


def test_current_tier_fits_returns_same_decision() -> None:
    """A session under the routed tier's ceiling keeps the decision untouched."""
    context_budget.record_context_size("s", 100000, 0)  # < fast ceiling 187712
    decision = _decision()
    routes = _routes({"fast": _oauth_tier(200000, max_tokens=8192)})
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert result is decision


def test_unknown_session_routes_unchanged() -> None:
    """A first-seen session fits (no record) and keeps the routed tier."""
    decision = _decision()
    routes = _routes({"code": _oauth_tier(1000000)})
    result = route_dispatch._context_budget_decision(
        decision, "unseen", group=_GROUP, routes_loader=lambda: routes
    )
    assert result is decision


def test_current_tier_without_window_never_escalates() -> None:
    """A routed tier with no window is treated as fitting even for a huge size."""
    context_budget.record_context_size("s", 999999, 0)
    decision = _decision(tier_cfg=_oauth_tier(None))
    routes = _routes({"code": _oauth_tier(1000000)})
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert result is decision


def test_overflow_escalates_to_first_fitting_higher_tier() -> None:
    """An overflow of fast escalates to code (the first higher tier that fits)."""
    context_budget.record_context_size("s", 187712, 0)  # == fast ceiling -> overflows
    decision = _decision()
    routes = _routes(
        {
            "fast": _oauth_tier(200000, max_tokens=8192),  # ceiling 187712 -> overflow
            "code": _oauth_tier(1000000),  # ceiling 963904 -> fits
            "structured": _oauth_tier(1000000),
        }
    )
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert isinstance(result, route_dispatch.RouteDecision)
    assert result.tier == "code"
    assert result.tier_cfg["context_window"] == 1000000
    # Untouched request fields are preserved on the escalated decision.
    assert result.requested_model == "claude-opus-4-8"
    assert result.names == ["Bash"]
    assert result.credential.auth_mode == "oauth"


def test_overflow_skips_overflowing_higher_tier_to_next() -> None:
    """A higher tier that also overflows is skipped; the next fitting one wins."""
    context_budget.record_context_size("s", 187712, 0)
    decision = _decision()
    routes = _routes(
        {
            "fast": _oauth_tier(200000, max_tokens=8192),  # ceiling 187712 -> overflow
            "code": _oauth_tier(200000),  # ceiling 163904 -> overflow (187712 >= 163904)
            "structured": _oauth_tier(1000000),  # fits
        }
    )
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert isinstance(result, route_dispatch.RouteDecision)
    assert result.tier == "structured"


def test_overflow_skips_candidate_without_credential() -> None:
    """A higher tier with no resolvable credential is skipped, not routed to."""
    context_budget.record_context_size("s", 187712, 0)
    decision = _decision()
    routes = _routes(
        {
            "fast": _oauth_tier(200000, max_tokens=8192),
            "code": _apikey_tier(1000000, key_env="ACR_DEFINITELY_MISSING_ENV_XYZ"),
            "structured": _oauth_tier(1000000),
        }
    )
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert isinstance(result, route_dispatch.RouteDecision)
    assert result.tier == "structured"


def test_no_higher_tier_fits_forces_premium_guard() -> None:
    """When every higher tier also overflows, force premium with the routed tier."""
    context_budget.record_context_size("s", 999999, 0)
    decision = _decision()
    routes = _routes(
        {
            "fast": _oauth_tier(200000, max_tokens=8192),
            "code": _oauth_tier(200000),
            "structured": _oauth_tier(200000),
        }
    )
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert isinstance(result, route_dispatch.RouteAttempt)
    assert result.response is None  # forces passthrough
    assert result.reason == "context_window_guard"
    assert result.tier == "fast"  # the originally routed tier, not a candidate
    assert result.model == "claude-opus-4-8"
    assert result.tool_names == ["Bash"]


def test_overflow_with_no_higher_tiers_configured_forces_premium() -> None:
    """A top cheap tier (no ladder above it) that overflows falls to premium."""
    context_budget.record_context_size("s", 999999, 0)
    decision = _decision(tier="structured", tier_cfg=_oauth_tier(200000, max_tokens=8192))
    routes = _routes({"structured": _oauth_tier(200000, max_tokens=8192)})
    result = route_dispatch._context_budget_decision(
        decision, "s", group=_GROUP, routes_loader=lambda: routes
    )
    assert isinstance(result, route_dispatch.RouteAttempt)
    assert result.reason == "context_window_guard"
    assert result.tier == "structured"


# --- orchestrator premium usage callback ------------------------------------


def _usage(
    input_tokens: int,
    output_tokens: int,
    *,
    cache_read: int = 0,
    cache_creation: int = 0,
) -> dict[str, int]:
    """Build a passthrough usage dict as the callback receives it."""
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_creation,
    }


def test_premium_callback_records_session_size() -> None:
    """A completed passthrough teaches the guard the real premium size."""
    m = cast("metrics.Metrics", MagicMock())
    callback = orchestrator._premium_usage_callback(m=m, request_id="r", session="s")
    callback(200, _usage(187712, 0), 1.0)
    assert context_budget.would_overflow("s", context_window=200000, output_reserve=8192) is True


def test_premium_callback_counts_cache_tokens_in_session_size() -> None:
    """A cache-heavy passthrough is sized by input + cache buckets + output.

    The tiny uncached suffix (input 200, output 0) alone would leave the session
    routable; the 190K cached prefix in the two cache buckets is what pushes it
    over the ceiling. Without the cache buckets the guard would never trip.
    """
    m = cast("metrics.Metrics", MagicMock())
    callback = orchestrator._premium_usage_callback(m=m, request_id="r", session="s")
    callback(200, _usage(200, 0, cache_read=185000, cache_creation=2600), 1.0)
    # 200 + 185000 + 2600 + 0 = 187800 >= ceiling 187712 -> trips.
    assert context_budget.would_overflow("s", context_window=200000, output_reserve=8192) is True


def test_premium_callback_none_session_records_nothing() -> None:
    """A passthrough with no session fingerprint records nothing."""
    m = cast("metrics.Metrics", MagicMock())
    callback = orchestrator._premium_usage_callback(m=m, request_id="r", session=None)
    callback(200, _usage(187712, 0), 1.0)
    assert len(context_budget._last_context_tokens) == 0
