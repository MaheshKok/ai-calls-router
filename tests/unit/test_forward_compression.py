"""Adversarial tests for wire-aware forward-body compression.

Covers the contract of ``forward_compression``: DeepSeek upstreams and
unparseable, non-object, or unknown-wire bodies relay byte-identical; any
compressor error fails open; a turn that shrinks nothing relays byte-identical;
and a real shrink is mapped back into the originating wire by tool-call id while
the input body is never mutated. The headroom-backed ``compress_litellm_messages``
wrapper is stubbed so the map-back and measurement logic can be asserted without
depending on headroom's near-limit gating heuristics.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import pytest

from ai_calls_router.accounting.shrink_stats import ShrinkStats
from ai_calls_router.routing import forward_compression

if TYPE_CHECKING:
    from ai_calls_router._lib.types import JsonArray, JsonObject

_SHRUNK = "S"  # Stand-in compressed tool output, far shorter than any input.


def _shrink_tool_messages(
    messages: JsonArray, *, model: str, model_limit: int = 0, enable_text_ml: bool = False
) -> tuple[JsonArray, ShrinkStats]:
    """Stub compressor: collapse every role=tool content to a 1-char string."""
    out: list[JsonObject] = []
    for msg in messages:
        if (
            isinstance(msg, dict)
            and msg.get("role") == "tool"
            and isinstance(msg.get("content"), str)
        ):
            out.append({**msg, "content": _SHRUNK})
        else:
            out.append(msg)  # type: ignore[arg-type]
    return out, ShrinkStats("compress", 0, 0)


def _identity(
    messages: JsonArray, *, model: str, model_limit: int = 0, enable_text_ml: bool = False
) -> tuple[JsonArray, ShrinkStats]:
    """Stub compressor that changes nothing (no tool output is shrinkable)."""
    return messages, ShrinkStats("none", 0, 0)


def _boom(*_args: object, **_kwargs: object) -> tuple[JsonArray, ShrinkStats]:
    """Stub compressor that raises, standing in for a headroom failure."""
    raise RuntimeError("headroom exploded")


def _patch_compressor(monkeypatch: pytest.MonkeyPatch, fn: object) -> None:
    monkeypatch.setattr(forward_compression, "compress_litellm_messages", fn)


@pytest.fixture(autouse=True)
def _clear_anthropic_block_cache() -> None:
    forward_compression._ANTHROPIC_BLOCK_CACHE.clear()


def _anthropic_body(*tool_outputs: tuple[str, str]) -> JsonObject:
    """Build an Anthropic body with assistant tool_use + user tool_result blocks."""
    tool_use = [
        {"type": "tool_use", "id": tid, "name": "exec", "input": {}} for tid, _ in tool_outputs
    ]
    tool_result = [
        {"type": "tool_result", "tool_use_id": tid, "content": text} for tid, text in tool_outputs
    ]
    return {
        "model": "claude-test",
        "max_tokens": 1000,
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": tool_use},
            {"role": "user", "content": tool_result},
        ],
    }


def _responses_body(*tool_outputs: tuple[str, str]) -> JsonObject:
    """Build a Responses body with function_call + function_call_output items."""
    items: list[JsonObject] = [{"type": "message", "role": "user", "content": "go"}]
    for call_id, text in tool_outputs:
        items.append(
            {"type": "function_call", "call_id": call_id, "name": "exec", "arguments": "{}"}
        )
        items.append({"type": "function_call_output", "call_id": call_id, "output": text})
    return {"model": "gpt-test", "input": items}


def test_anthropic_prompt_cache_adds_top_level_marker_without_mutating() -> None:
    body = _anthropic_body(("call_1", "ok"))

    out, applied = forward_compression.apply_anthropic_prompt_cache(body)

    assert applied is True
    assert body.get("cache_control") is None
    assert out["cache_control"] == {"type": "ephemeral"}


def test_anthropic_prompt_cache_skips_existing_policy() -> None:
    body = {**_anthropic_body(("call_1", "ok")), "cache_control": {"type": "ephemeral"}}

    out, applied = forward_compression.apply_anthropic_prompt_cache(body)

    assert applied is False
    assert out is body


def test_anthropic_prompt_cache_skips_when_breakpoint_slots_are_full() -> None:
    body = _anthropic_body(("call_1", "ok"))
    body["tools"] = [
        {"name": f"tool_{idx}", "cache_control": {"type": "ephemeral"}} for idx in range(4)
    ]

    out, applied = forward_compression.apply_anthropic_prompt_cache(body)

    assert applied is False
    assert out is body


def test_anthropic_prompt_cache_skips_existing_nested_policy_after_tools() -> None:
    body = _anthropic_body(("call_1", "ok"))
    body["tools"] = [{"name": "exec"}]
    body["system"] = [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}]

    out, applied = forward_compression.apply_anthropic_prompt_cache(body)

    assert applied is False
    assert out is body


def test_prompt_cache_opt_in_reserializes_anthropic_body_without_shrink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _identity)
    raw = json.dumps(_anthropic_body(("call_1", "ok"))).encode()

    out, stats = forward_compression.compress_forward_body(
        raw,
        request_path="/v1/messages",
        upstream="https://api.anthropic.com",
        prompt_cache=True,
    )

    sent = json.loads(out)
    assert sent["cache_control"] == {"type": "ephemeral"}
    assert stats.path == "none"


# ── read-dedupe (Read lifecycle) contract ──────────────────────────────────

_BIG_READ = "src line\n" * 80  # > headroom min_size_bytes (512) so a superseded read collapses


def _anthropic_read_body(path: str, *read_ids: str) -> JsonObject:
    """Anthropic body: N native Read tool_use of one file + a tool_result each."""
    messages: list[JsonObject] = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    for rid in read_ids:
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": rid, "name": "Read", "input": {"file_path": path}}
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": rid, "content": f"{_BIG_READ}{rid}"}
                ],
            }
        )
    return {"model": "claude-test", "max_tokens": 1000, "messages": messages}


def test_read_dedupe_collapses_superseded_read_via_real_lifecycle() -> None:
    # Spec: the earlier Read of a re-read file collapses to a marker; the latest
    # Read is untouched; the input body is never mutated. Real headroom lifecycle.
    pytest.importorskip("headroom.transforms.read_lifecycle")
    body = _anthropic_read_body("/a.py", "r1", "r2")
    first_before = body["messages"][2]["content"][0]["content"]
    latest_before = body["messages"][4]["content"][0]["content"]

    out, stats = forward_compression.compress_anthropic(body, read_dedupe=True)

    assert stats.chars_saved > 0
    assert out["messages"][2]["content"][0]["content"] != first_before
    assert "superseded" in out["messages"][2]["content"][0]["content"]
    assert out["messages"][4]["content"][0]["content"] == latest_before
    assert body["messages"][2]["content"][0]["content"] == first_before


def test_read_dedupe_is_deterministic_across_turns() -> None:
    # Cache safety: the same history yields byte-identical output every call.
    pytest.importorskip("headroom.transforms.read_lifecycle")
    first, _ = forward_compression.compress_anthropic(
        _anthropic_read_body("/a.py", "r1", "r2"), read_dedupe=True
    )
    second, _ = forward_compression.compress_anthropic(
        _anthropic_read_body("/a.py", "r1", "r2"), read_dedupe=True
    )
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_read_dedupe_off_leaves_superseded_read_byte_identical() -> None:
    pytest.importorskip("headroom.transforms.read_lifecycle")
    body = _anthropic_read_body("/a.py", "r1", "r2")

    out, stats = forward_compression.compress_anthropic(body, read_dedupe=False)

    assert out is body
    assert stats.path == "none"


def test_read_dedupe_forwards_lifecycle_result_downstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _identity)
    body = _anthropic_body(("r1", _BIG_READ), ("r2", _BIG_READ))
    collapsed = json.loads(json.dumps(body["messages"]))
    collapsed[2]["content"][0]["content"] = "MARK"
    monkeypatch.setattr(forward_compression, "_run_read_lifecycle", lambda _m: collapsed)

    out, stats = forward_compression.compress_anthropic(body, read_dedupe=True)

    assert out["messages"][2]["content"][0]["content"] == "MARK"
    assert stats.path == "compress"
    assert stats.chars_saved > 0


def test_read_dedupe_relays_unchanged_when_lifecycle_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _identity)
    monkeypatch.setattr(forward_compression, "_run_read_lifecycle", lambda _m: None)
    body = _anthropic_body(("r1", "x"))

    out, stats = forward_compression.compress_anthropic(body, read_dedupe=True)

    assert out is body
    assert stats.path == "none"


def test_read_dedupe_off_does_not_invoke_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _identity)

    def _explode(_m: object) -> list[JsonObject]:
        raise AssertionError("lifecycle ran with read_dedupe off")

    monkeypatch.setattr(forward_compression, "_run_read_lifecycle", _explode)

    out, _ = forward_compression.compress_anthropic(_anthropic_body(("r1", "x")), read_dedupe=False)
    assert out is not None


def test_read_dedupe_flag_propagates_through_forward_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, bool] = {}

    def _spy(_m: object) -> None:
        seen["called"] = True
        return

    monkeypatch.setattr(forward_compression, "_run_read_lifecycle", _spy)
    raw = json.dumps(_anthropic_body(("r1", "x"))).encode()

    forward_compression.compress_forward_body(
        raw,
        request_path="/v1/messages",
        upstream="https://api.anthropic.com",
        read_dedupe=True,
    )

    assert seen.get("called") is True


def test_run_read_lifecycle_fails_open_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    read_lifecycle = pytest.importorskip("headroom.transforms.read_lifecycle")

    class _Boom:
        def __init__(self, *_a: object, **_k: object) -> None: ...

        def apply(self, *_a: object, **_k: object) -> object:
            raise RuntimeError("boom")

    monkeypatch.setattr(read_lifecycle, "ReadLifecycleManager", _Boom)

    assert forward_compression._run_read_lifecycle([{"role": "user", "content": "x"}]) is None


def test_run_read_lifecycle_returns_none_when_headroom_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "headroom.transforms.read_lifecycle", None)

    assert forward_compression._run_read_lifecycle([{"role": "user", "content": "x"}]) is None


# ── skip / fail-open contract (no compressor stub needed) ──────────────────


def test_deepseek_upstream_relays_byte_identical_without_compressing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _boom)  # would raise if compression ran
    raw = json.dumps(_anthropic_body(("call_1", "x" * 5000))).encode()
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.deepseek.com/v1"
    )
    assert out is raw
    assert stats.chars_saved == 0
    assert stats.path == "none"


def test_unparseable_body_fails_open_to_original_bytes() -> None:
    raw = b"not json {{{"
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.anthropic.com"
    )
    assert out is raw
    assert stats.chars_saved == 0


def test_non_object_json_body_relays_unchanged() -> None:
    raw = b"[1, 2, 3]"
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.anthropic.com"
    )
    assert out is raw
    assert stats.path == "none"


def test_unknown_wire_path_relays_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    raw = json.dumps(_anthropic_body(("call_1", "x" * 5000))).encode()
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/embeddings", upstream="https://api.openai.com"
    )
    assert out is raw
    assert stats.chars_saved == 0


def test_compressor_exception_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _boom)
    raw = json.dumps(_anthropic_body(("call_1", "x" * 5000))).encode()
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.anthropic.com"
    )
    assert out is raw
    assert stats.path == "none"


def test_no_savings_returns_byte_identical_object(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _identity)
    raw = json.dumps(_anthropic_body(("call_1", "x" * 5000))).encode()
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.anthropic.com"
    )
    assert out is raw  # not re-serialized -> upstream prompt cache stays intact
    assert stats.chars_saved == 0


# ── realized compression + id-keyed map-back ───────────────────────────────


def test_anthropic_shrink_reserializes_and_reports_savings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    raw = json.dumps(_anthropic_body(("call_1", "x" * 5000))).encode()
    out, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.anthropic.com"
    )
    assert out is not raw
    assert stats.chars_saved > 0
    body = json.loads(out)
    block = body["messages"][2]["content"][0]
    assert block["content"] == _SHRUNK


def test_anthropic_maps_each_output_to_its_own_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    body = _anthropic_body(("call_1", "a" * 4000), ("call_2", "b" * 4000))
    new_body, stats = forward_compression.compress_anthropic(body)
    results = {b["tool_use_id"]: b["content"] for b in new_body["messages"][2]["content"]}
    assert results == {"call_1": _SHRUNK, "call_2": _SHRUNK}
    assert stats.chars_saved > 0


def test_anthropic_block_cache_reuses_first_compressed_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def _unstable_compressor(
        messages: JsonArray, *, model: str, model_limit: int = 0, enable_text_ml: bool = False
    ) -> tuple[JsonArray, ShrinkStats]:
        nonlocal calls
        calls += 1
        return [
            {**msg, "content": f"S{calls}"}
            if isinstance(msg, dict) and msg.get("role") == "tool"
            else msg
            for msg in messages
        ], ShrinkStats("compress", 0, 0)

    _patch_compressor(monkeypatch, _unstable_compressor)
    body = _anthropic_body(("call_1", "x" * 4000))

    first, _ = forward_compression.compress_anthropic(body)
    second, _ = forward_compression.compress_anthropic(body)

    assert first["messages"][2]["content"][0]["content"] == "S1"
    assert second["messages"][2]["content"][0]["content"] == "S1"
    assert calls == 1


def test_anthropic_non_shrinking_block_caches_negative_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A block that does not shrink must cache the negative result so a repeated
    # identical block is not recompressed on every turn.
    calls = 0

    def _no_shrink(
        messages: JsonArray, *, model: str, model_limit: int = 0, enable_text_ml: bool = False
    ) -> tuple[JsonArray, ShrinkStats]:
        nonlocal calls
        calls += 1
        return messages, ShrinkStats("none", 0, 0)  # content unchanged -> no shrink

    _patch_compressor(monkeypatch, _no_shrink)
    body = _anthropic_body(("call_1", "x" * 4000))

    forward_compression.compress_anthropic(body)
    forward_compression.compress_anthropic(body)

    assert calls == 1  # second turn served the cached negative, never recompressed


def test_block_cache_evicts_only_least_recently_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """At the cap the LRU drops the oldest entry, not the whole cache.

    Derived from the LRU contract: with a cap of 2, inserting a third key must
    evict exactly one -- the least-recently-used -- and keep the other two. A
    clear-all eviction (the old behaviour) would leave only the newest key.
    """
    monkeypatch.setattr(forward_compression, "_ANTHROPIC_BLOCK_CACHE_MAX", 2)
    cache = forward_compression._ANTHROPIC_BLOCK_CACHE

    forward_compression._cache_anthropic_block("a", "A")
    forward_compression._cache_anthropic_block("b", "B")
    forward_compression._cache_anthropic_block("c", "C")  # over cap -> evict oldest ("a")

    assert "a" not in cache
    assert list(cache.items()) == [("b", "B"), ("c", "C")]


def test_block_cache_write_refreshes_recency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-writing an existing key moves it to most-recent so the other is evicted next."""
    monkeypatch.setattr(forward_compression, "_ANTHROPIC_BLOCK_CACHE_MAX", 2)
    cache = forward_compression._ANTHROPIC_BLOCK_CACHE

    forward_compression._cache_anthropic_block("a", "A")
    forward_compression._cache_anthropic_block("b", "B")
    forward_compression._cache_anthropic_block("a", "A2")  # refreshes "a"; "b" now oldest
    forward_compression._cache_anthropic_block("c", "C")  # evicts "b", not "a"

    assert "b" not in cache
    assert list(cache.items()) == [("a", "A2"), ("c", "C")]


def test_anthropic_mixed_content_tool_result_is_left_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A tool_result mixing text + image must never collapse to a bare string,
    # which would drop the image. The block is skipped before compression, so
    # _boom (raises if it runs) proves the compressor was never reached.
    _patch_compressor(monkeypatch, _boom)
    mixed: JsonArray = [
        {"type": "text", "text": "x" * 4000},
        {"type": "image", "source": {"type": "base64", "data": "iVBOR"}},
    ]
    body: JsonObject = {
        "model": "claude-test",
        "max_tokens": 1000,
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "call_1", "name": "exec", "input": {}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": mixed}],
            },
        ],
    }

    new_body, stats = forward_compression.compress_anthropic(body)

    assert new_body is body
    assert new_body["messages"][2]["content"][0]["content"] == mixed
    assert stats.path == "none"


def test_anthropic_does_not_mutate_input_body(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    body = _anthropic_body(("call_1", "x" * 4000))
    before = json.dumps(body, sort_keys=True)
    forward_compression.compress_anthropic(body)
    assert json.dumps(body, sort_keys=True) == before


def test_anthropic_without_tool_results_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    body: JsonObject = {"model": "claude-test", "messages": [{"role": "user", "content": "hi"}]}
    new_body, stats = forward_compression.compress_anthropic(body)
    assert new_body is body
    assert stats.chars_saved == 0


def test_anthropic_no_savings_keeps_measured_shrink_denominator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _identity)
    body = _anthropic_body(("call_1", "x" * 4000))

    new_body, stats = forward_compression.compress_anthropic(body)

    assert new_body is body
    assert stats.chars_before == stats.chars_after
    assert stats.chars_before > 0


def test_anthropic_non_list_messages_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _boom)  # malformed input must not reach the compressor
    body: JsonObject = {"model": "claude-test", "messages": "not-a-list"}
    new_body, stats = forward_compression.compress_anthropic(body)
    assert new_body is body
    assert stats.chars_saved == 0


def test_responses_non_list_input_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _boom)
    body: JsonObject = {"model": "gpt-test", "input": "not-a-list"}
    new_body, stats = forward_compression.compress_responses(body)
    assert new_body is body
    assert stats.chars_saved == 0


def test_responses_maps_output_back_by_call_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    body = _responses_body(("call_1", "a" * 4000), ("call_2", "b" * 4000))
    new_body, stats = forward_compression.compress_responses(body)
    outputs = {
        i["call_id"]: i["output"] for i in new_body["input"] if i["type"] == "function_call_output"
    }
    assert outputs == {"call_1": _SHRUNK, "call_2": _SHRUNK}
    assert stats.chars_saved > 0


def test_responses_does_not_mutate_input_body(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    body = _responses_body(("call_1", "x" * 4000))
    before = json.dumps(body, sort_keys=True)
    forward_compression.compress_responses(body)
    assert json.dumps(body, sort_keys=True) == before


def test_openai_chat_replaces_messages_when_shrunk(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _shrink_tool_messages)
    body: JsonObject = {
        "model": "gpt-test",
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "call_1", "content": "x" * 4000},
        ],
    }
    new_body, stats = forward_compression.compress_openai_chat(body)
    assert new_body["messages"][1]["content"] == _SHRUNK
    assert stats.chars_saved > 0


# ── content_types propagation from the inner compressor stat ────────────────


def _typed_compressor(content_types: tuple[str, ...], *, shrink: bool) -> object:
    """Build a stub compressor that reports headroom's content_types.

    Args:
        content_types: The labels the inner ShrinkStats should carry.
        shrink: When True, collapse each tool content to ``_SHRUNK`` (a real
            reduction); when False, return the messages unchanged so the outer
            compressor takes its no-op branch while classification is still set.
    """

    def _fn(
        messages: JsonArray, *, model: str, model_limit: int = 0, enable_text_ml: bool = False
    ) -> tuple[JsonArray, ShrinkStats]:
        if not shrink:
            return messages, ShrinkStats("none", 0, 0, content_types)
        out: list[JsonObject] = []
        for msg in messages:
            if (
                isinstance(msg, dict)
                and msg.get("role") == "tool"
                and isinstance(msg.get("content"), str)
            ):
                out.append({**msg, "content": _SHRUNK})
            else:
                out.append(msg)  # type: ignore[arg-type]
        return out, ShrinkStats("compress", 0, 0, content_types)

    return _fn


def test_openai_chat_propagates_content_types_on_shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _typed_compressor(("smart_crusher",), shrink=True))
    body: JsonObject = {
        "model": "gpt-test",
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "call_1", "content": "x" * 4000},
        ],
    }
    _, stats = forward_compression.compress_openai_chat(body)
    assert stats.path == "compress"
    assert stats.content_types == ("smart_crusher",)


def test_openai_chat_propagates_content_types_when_nothing_shrank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Even when headroom leaves the output verbatim (an excluded tool), the label
    # it assigned must ride the no-op stat so the dashboard shows *why* saved is 0.
    _patch_compressor(monkeypatch, _typed_compressor(("excluded",), shrink=False))
    body: JsonObject = {
        "model": "gpt-test",
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "call_1", "content": "x" * 4000},
        ],
    }
    new_body, stats = forward_compression.compress_openai_chat(body)
    assert new_body is body
    assert stats.path == "none"
    assert stats.content_types == ("excluded",)


def test_anthropic_propagates_content_types_on_shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _typed_compressor(("smart_crusher",), shrink=True))
    _, stats = forward_compression.compress_anthropic(_anthropic_body(("call_1", "x" * 4000)))
    assert stats.chars_saved > 0
    assert stats.content_types == ("smart_crusher",)


def test_anthropic_all_excluded_reports_content_types_at_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # tool_result blocks exist (by_id is non-empty) but headroom shrank nothing:
    # the returned stat is path="none" yet still carries the ("excluded",) label.
    _patch_compressor(monkeypatch, _typed_compressor(("excluded",), shrink=False))
    new_body, stats = forward_compression.compress_anthropic(
        _anthropic_body(("call_1", "x" * 4000))
    )
    assert new_body is not None
    assert stats.path == "none"
    assert stats.chars_saved == 0
    assert stats.content_types == ("excluded",)


def test_anthropic_excluded_shorter_output_stays_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _typed_compressor(("excluded",), shrink=True))
    body = _anthropic_body(("call_1", json.dumps([{"id": 1, "value": 2}])))

    new_body, stats = forward_compression.compress_anthropic(body)

    assert new_body is body
    assert stats.path == "none"
    assert stats.chars_saved == 0
    assert stats.content_types == ("excluded",)


def test_responses_propagates_content_types_on_shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_compressor(monkeypatch, _typed_compressor(("smart_crusher",), shrink=True))
    _, stats = forward_compression.compress_responses(_responses_body(("call_1", "x" * 4000)))
    assert stats.chars_saved > 0
    assert stats.content_types == ("smart_crusher",)


def test_responses_all_excluded_reports_content_types_at_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_compressor(monkeypatch, _typed_compressor(("excluded",), shrink=False))
    new_body, stats = forward_compression.compress_responses(
        _responses_body(("call_1", "x" * 4000))
    )
    assert new_body is not None
    assert stats.path == "none"
    assert stats.content_types == ("excluded",)


def test_forward_body_surfaces_content_types_on_shrink(monkeypatch: pytest.MonkeyPatch) -> None:
    # End-to-end: the compress_forward_body wrapper hands the caller the label so
    # the metrics writer can persist it, not just the per-wire helpers.
    _patch_compressor(monkeypatch, _typed_compressor(("smart_crusher",), shrink=True))
    raw = json.dumps(_anthropic_body(("call_1", "x" * 5000))).encode()
    _, stats = forward_compression.compress_forward_body(
        raw, request_path="/v1/messages", upstream="https://api.anthropic.com"
    )
    assert stats.content_types == ("smart_crusher",)


# ── enable_text_ml flag forwarding ─────────────────────────────────────────


def _recording_compressor() -> tuple[object, list[bool]]:
    """Build an identity compressor that records each enable_text_ml it sees."""
    seen: list[bool] = []

    def _record(
        messages: JsonArray, *, model: str, model_limit: int = 0, enable_text_ml: bool = False
    ) -> tuple[JsonArray, ShrinkStats]:
        seen.append(enable_text_ml)
        return messages, ShrinkStats("none", 0, 0)

    return _record, seen


@pytest.mark.parametrize(
    ("builder", "request_path"),
    [
        (lambda: _anthropic_body(("call_1", "x" * 4000)), "/v1/messages"),
        (lambda: _responses_body(("call_1", "x" * 4000)), "/v1/responses"),
    ],
)
def test_forward_body_threads_enable_text_ml_true(
    monkeypatch: pytest.MonkeyPatch, *, builder: object, request_path: str
) -> None:
    # An opted-in tier must reach the headroom wrapper with enable_text_ml=True
    # so its lossy ML text compressor runs; default-off would silently disable it.
    record, seen = _recording_compressor()
    _patch_compressor(monkeypatch, record)
    raw = json.dumps(builder()).encode()  # type: ignore[operator]
    forward_compression.compress_forward_body(
        raw, request_path=request_path, upstream="https://chatgpt.com", enable_text_ml=True
    )
    assert seen == [True]


def test_forward_body_defaults_enable_text_ml_false(monkeypatch: pytest.MonkeyPatch) -> None:
    # Premium passthrough (orchestrator) passes no flag; the wrapper must see
    # False so installing the ML extra never changes lossless passthrough.
    record, seen = _recording_compressor()
    _patch_compressor(monkeypatch, record)
    raw = json.dumps(_responses_body(("call_1", "x" * 4000))).encode()
    forward_compression.compress_forward_body(
        raw, request_path="/v1/responses", upstream="https://chatgpt.com"
    )
    assert seen == [False]


def test_compress_responses_forwards_enable_text_ml(monkeypatch: pytest.MonkeyPatch) -> None:
    # codex_direct calls compress_responses directly with the tier flag; verify
    # that entry point forwards it (not only the compress_forward_body wrapper).
    record, seen = _recording_compressor()
    _patch_compressor(monkeypatch, record)
    forward_compression.compress_responses(
        _responses_body(("call_1", "x" * 4000)), enable_text_ml=True
    )
    assert seen == [True]


# ── pure helpers ───────────────────────────────────────────────────────────


def test_responses_input_to_openai_preserves_ids_and_skips_non_dict() -> None:
    items = [
        "garbage-non-dict-item",
        {"type": "message", "role": "user", "content": "go"},
        {"type": "function_call", "call_id": "call_9", "name": "exec", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_9", "output": "result"},
    ]
    msgs = forward_compression._responses_input_to_openai(items)
    assert msgs[0] == {"role": "user", "content": "go"}  # non-dict item dropped
    assert msgs[1]["tool_calls"][0]["id"] == "call_9"
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_9", "content": "result"}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain", "plain"),
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "ab"),
        (["bare", {"type": "text", "text": "y"}], "barey"),
        ([{"type": "image"}], ""),
        (42, ""),
        (None, ""),
    ],
)
def test_flatten_text(value: object, expected: str) -> None:
    assert forward_compression._flatten_text(value) == expected  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain", "plain"),  # bare string passes through
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "a\nb"),  # pure text
        ([{"type": "text", "text": "a"}, {"type": "image"}], None),  # mixed -> skip
        ([{"type": "image"}], None),  # non-text only -> skip
        (["not-a-dict"], None),  # non-dict block -> skip
        ([], None),  # empty list -> skip (nothing to compress)
        (42, "42"),  # non-list, non-str -> str()
    ],
)
def test_flatten_anthropic_tool_result_content(value: object, expected: object) -> None:
    result = forward_compression._flatten_anthropic_tool_result_content(value)  # type: ignore[arg-type]
    assert result == expected
