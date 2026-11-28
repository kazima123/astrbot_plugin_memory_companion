"""Reliable sources must remain visible only in their owning bot partition."""

from dataclasses import replace

import pytest

from .test_source_capture_lifecycle_p1 import event
from .test_source_query import ctx, service


@pytest.mark.asyncio
@pytest.mark.parametrize("use_fast_path", [True, False], ids=["single-transaction", "staged"])
async def test_capture_persists_owning_bot_partition(service, ctx, monkeypatch, use_fast_path):
    capture = service.capture
    if not use_fast_path:
        monkeypatch.setattr(capture.store, "stage_and_commit_incoming", None)
    other_bot = replace(ctx, bot_id="other-bot")

    first = await capture.incoming(event("给第一个机器人的原话", ctx.message_id), ctx)
    second = await capture.incoming(event("给另一个机器人的原话", ctx.message_id), other_bot)

    assert first["status"] == second["status"] == "committed"
    assert first["source_key"] != second["source_key"]
    rows = service.store._conn.execute(
        "SELECT bot_id, content FROM timeline WHERE message_id=? ORDER BY bot_id", (ctx.message_id,)
    ).fetchall()
    assert [tuple(row) for row in rows] == [
        (other_bot.bot_id, "给另一个机器人的原话"),
        (ctx.bot_id, "给第一个机器人的原话"),
    ], "retaining an adapter message ID must not mix originals across bot accounts"
