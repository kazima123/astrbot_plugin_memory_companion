"""Every legacy bridge profile honors the live recall policy of its window."""

from unittest.mock import AsyncMock

import pytest

from core.bridge import MemoryCompanionBridge
from .test_reply_continuity import service


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("scope", "session_id", "group_id", "window_id"),
    [
        ("private", "qq:FriendMessage:u1", "", "u1"),
        ("group", "qq:GroupMessage:g1", "g1", "g1"),
    ],
)
@pytest.mark.parametrize("profile", [None, "", "schedule_fast", "outfit_fast"])
async def test_legacy_recall_bridge_obeys_window_policy(service, scope, session_id, group_id, window_id, profile):
    ctx = dict(scope=scope, session_id=session_id, platform="qq", user_id="u1", group_id=group_id, bot_id="b1")
    bridge = MemoryCompanionBridge(service)
    reader = AsyncMock(return_value=[])
    service.core_memories_for_context = reader

    async def compose():
        if profile is None:
            return await bridge.compose_injection("还记得之前的安排吗？", session_context=ctx)
        return await bridge.compose_context(query="还记得之前的安排吗？", session_context=ctx, retrieval_profile=profile)

    await compose()
    reader.assert_awaited_once()
    reader.reset_mock()

    await service.store.upsert_acl_policy(window_scope=scope, window_id=window_id, recall_enabled=False)

    assert await compose() == ""
    reader.assert_not_awaited(), "an opted-out window must not read memory even for a legacy or fast bridge request"
