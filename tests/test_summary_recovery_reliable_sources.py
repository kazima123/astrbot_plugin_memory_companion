from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from .package_bootstrap import bootstrap_package

ROOT = bootstrap_package()
from astrbot_plugin_memory_companion.core.models import SessionContext, utc_now
from astrbot_plugin_memory_companion.core.service import MemoryCompanionService


class Plain:
    def __init__(self, text):
        self.text = text


@pytest.fixture
async def service(tmp_path):
    value = MemoryCompanionService(
        context=None,
        config={"memory_summary": {"enabled": False, "recovery_enabled": False}},
        plugin_root=ROOT,
        data_dir=tmp_path,
    )
    try:
        await value.initialize_database()
        yield value
    finally:
        await value.aclose()


def session(scope):
    return SessionContext(
        scope=scope,
        session_id="qq:FriendMessage:peer" if scope == "private" else "qq:GroupMessage:group",
        platform="qq",
        user_id="peer",
        group_id="" if scope == "private" else "group",
        bot_id="bot-one",
        persona_id="persona-one",
    )


async def capture_turn(service, ctx, *, reply_ctx=None):
    text = "我今天选了龙井。"
    event = SimpleNamespace(
        message_obj=SimpleNamespace(message_id="native-message", message=[Plain(text)], timestamp=0),
        message_str=text,
    )
    incoming = await service.capture.incoming(event, ctx)
    identity = service.capture.identity(reply_ctx or ctx, direction="outgoing", message="sent:native-message:1")
    outgoing = await service.capture.submit(identity, {
        "body": "记住你今天选了龙井。", "observed_at": utc_now(), "evidence": "adapter_completed",
    })
    assert incoming["status"] == outgoing["status"] == "committed"
    event_ids = [receipt["source_ref"].removeprefix("timeline:") for receipt in (incoming, outgoing)]
    rows = await service.store.get_timeline_by_ids(event_ids)
    return [rows[event_id] for event_id in event_ids]


@pytest.mark.parametrize("scope", ["private", "group"])
async def test_recover_existing_reliable_sources_without_duplicated_target_metadata(service, scope):
    ctx = session(scope)
    rows = await capture_turn(service, ctx)
    assert {row["event_type"] for row in rows} == {"user_message", "bot_response"}
    assert all(row["object_id"] == ctx.current_target_id for row in rows)
    target_keys = {"user_id", "participant_user_id", "group_id", "source_group_id"}
    # Older capture projections stored the target only in object_id. Keep the
    # real capture rows and ledger but recreate the earlier metadata shape.
    for row in rows:
        row["metadata"] = json.dumps({
            key: value for key, value in json.loads(row["metadata"]).items() if key not in target_keys
        })
        service.store._conn.execute("UPDATE timeline SET metadata=? WHERE id=?", (row["metadata"], row["id"]))

    window = await service.store.unsummarized_timeline_window(
        session_id=ctx.session_id, scope=scope, limit=10, exclude_assigned=True,
    )
    recovered, reason = service._summary_context_from_sources(ctx.session_id, scope, {}, window["rows"])
    assert reason == ""
    assert recovered.current_target_id == ctx.current_target_id

    batch_id = await service.store.create_summary_batch(ctx.session_id, scope, rows, metadata={})
    persisted = await service.store.get_summary_batch(batch_id)
    recovered, reason = await service._summary_recovery_context(persisted)
    assert reason == ""
    assert (recovered.current_target_id, recovered.bot_id, recovered.persona_id) == (
        ctx.current_target_id, ctx.bot_id, ctx.persona_id,
    )


@pytest.mark.parametrize(("scope", "change", "error"), [
    ("private", {"user_id": "different-peer"}, "user_conflict"),
    ("group", {"group_id": "different-group"}, "group_conflict"),
    ("private", {"bot_id": "different-bot"}, "bot_conflict"),
    ("group", {"persona_id": "different-persona"}, "persona_conflict"),
])
async def test_reliable_sources_do_not_recover_inconsistent_actor_or_target(service, scope, change, error):
    ctx = session(scope)
    rows = await capture_turn(service, ctx, reply_ctx=replace(ctx, **change))
    batch_id = await service.store.create_summary_batch(ctx.session_id, scope, rows, metadata={})
    persisted = await service.store.get_summary_batch(batch_id)

    assert await service._summary_recovery_context(persisted) == (None, error)
