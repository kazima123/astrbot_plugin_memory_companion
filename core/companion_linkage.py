"""private_companion v2 联动：向宿主注册外部记忆 provider。

private_companion 7.x（内部领域标识 ``private_companion.v2``）在宿主 Context 上挂
``_private_companion_memory_providers`` 注册表，第三方记忆插件通过
``companion.external-memory.v1`` 协议声明 read / write / summary 能力：

- 私聊回复前，V2 会调用 ``read`` 召回本插件记忆，注入「【外部记忆参考】」段；
- 记忆面板的 summary 统计优先走 ``summary`` 回调。

这里只声明 ``handles_model_memory=False``：V2 继续自己管模型记忆，本插件作为
「外部记忆源」参与。让 V2 完全让位需要完整的 owner 契约句柄（见
``companion_v2/adapters/astrbot/memory_owner.py`` 的 ``RENDER_EXTERNAL`` 分支），
不属于本模块职责。v1 的 ``get_memory_companion_bridge()`` 兼容探测保持不变，
两条路互不冲突。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import time
from typing import Any

from .astrbot_compat import logger
from .memory_lifecycle import evaluate_memory_lifecycle
from .models import SessionContext

REGISTRY_ATTRIBUTE = "_private_companion_memory_providers"
PROVIDER_API_VERSION = "companion.external-memory.v1"
PROVIDER_ID = "memory_companion"
DISPLAY_NAME = "我会牢牢记住你"
SUMMARY_CATEGORIES = ("profile", "preference", "relationship", "private_conversation", "other")
_QUERY_SEARCH_TIMEOUT_SECONDS = 3.0


def _clean(value: Any, limit: int = 200) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


def _int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, number))


class CompanionMemoryLinkage:
    """向 private_companion 注册 read / summary provider，并在卸载时注销。"""

    def __init__(self, plugin: Any) -> None:
        self.plugin = plugin
        self._registration_id = ""
        self._registry: Any = None
        self._task: asyncio.Task | None = None
        self._last_reason = ""

    # -- 状态 ---------------------------------------------------------------

    @property
    def registered(self) -> bool:
        return bool(self._registration_id)

    @property
    def _service(self) -> Any:
        return getattr(self.plugin, "service", None)

    def status(self) -> dict[str, Any]:
        return {
            "registered": bool(self._registration_id),
            "provider_id": PROVIDER_ID if self._registration_id else "",
            "registry_present": self._registry is not None,
            "last_reason": getattr(self, "_last_reason", ""),
        }

    # -- 注册 / 注销 --------------------------------------------------------

    def register(self) -> bool:
        """尝试注册。注册表不存在（private_companion 未加载）时返回 False。"""

        context = getattr(self.plugin, "context", None)
        if context is None:
            self._last_reason = "no_context"
            return False
        registry = getattr(context, REGISTRY_ATTRIBUTE, None)
        if self._registration_id:
            if registry is self._registry and not getattr(registry, "closed", False):
                return True
            # Companion hot reload replaces its host-local registry. A token
            # issued by the old host cannot declare the new host connected.
            self.unregister()
        register = getattr(registry, "register", None)
        if not callable(register):
            self._last_reason = "no_registry"
            return False
        try:
            registration_id = register(
                PROVIDER_ID,
                plugin=self.plugin,
                read=self._read,
                summary=self._summary,
                display_name=DISPLAY_NAME,
                priority=10,
                handles_model_memory=False,
                timeout_seconds=5.0,
                linked_memory_read=True,
            )
        except Exception as exc:  # 旧宿主不支持范围授权时不注册，禁止降级为按裸用户 ID 召回
            self._last_reason = "register_exc: %s" % (exc,)
            logger.info("[MemoryCompanion] private_companion provider 注册失败: %s", exc)
            return False
        if not isinstance(registration_id, str) or not registration_id:
            self._last_reason = "invalid_registration_id"
            return False
        self._last_reason = ""
        self._registration_id = registration_id
        self._registry = registry
        logger.info(
            "[MemoryCompanion] 已向 private_companion 注册外部记忆 provider id=%s",
            PROVIDER_ID,
        )
        return True

    def unregister(self) -> None:
        registry, registration_id = self._registry, self._registration_id
        self._registry = None
        self._registration_id = ""
        if registry is None or not registration_id:
            return
        try:
            unregister = getattr(registry, "unregister", None)
            if callable(unregister):
                unregister(registration_id)
        except Exception as exc:
            logger.debug("[MemoryCompanion] private_companion provider 注销失败: %s", exc)

    def start(self) -> None:
        """先同步注册一次，失败再挂后台重试（private_companion 可能晚加载）。"""

        if self._task is not None and not self._task.done():
            return
        try:
            first_ok = self.register()
        except Exception as exc:  # 注册失败不阻断插件
            first_ok = False
            logger.info("[MemoryCompanion] companion linkage 首次注册异常: %s", exc)
        if first_ok:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            logger.info("[MemoryCompanion] companion linkage 无事件循环，跳过重试: %s", exc)
            return
        self._task = loop.create_task(self._register_with_retry())
        logger.info("[MemoryCompanion] companion linkage 已排队后台重试注册")

    async def _register_with_retry(self) -> None:
        logger.info("[MemoryCompanion] companion linkage 重试任务启动")
        for attempt in range(30):
            if self.register():
                return
            if attempt in (0, 29):
                logger.info(
                    "[MemoryCompanion] private_companion provider 注册重试 %s/30 未成功: %s",
                    attempt + 1,
                    getattr(self, "_last_reason", "") or "unknown",
                )
            await asyncio.sleep(10.0)

    async def close(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        self.unregister()

    # -- provider 回调 ------------------------------------------------------

    def _authorize_scope(self, request: Any) -> tuple[Any, Any, dict[str, Any]]:
        registry = self._registry
        if registry is None or registry is not getattr(self.plugin.context, REGISTRY_ATTRIBUTE, None):
            raise ValueError("memory_registry_changed")
        authorize = getattr(registry, "authorize_memory_read", None)
        if not callable(authorize):
            raise ValueError("scoped_memory_authorization_required")
        scope = authorize(request)
        config = getattr(self._service, "config", None)
        if config is None or not config.bool("private_companion_bridge.enabled", True):
            raise ValueError("bridge_disabled")
        return authorize, config, scope

    async def _search_authorized_candidate_ids(
        self,
        contexts: list[SessionContext],
        query: str,
        *,
        limit: int,
    ) -> list[str]:
        """Run bounded semantic/keyword slot search per authorized private member."""
        search = getattr(self._service, "search_context_slots", None)
        if not callable(search):
            return []
        deadline = time.monotonic() + _QUERY_SEARCH_TIMEOUT_SECONDS
        scored: dict[str, float] = {}
        per_member_top_k = max(limit, 8)
        for member_ctx in contexts[:8]:
            remaining = deadline - time.monotonic()
            if remaining <= 0.08:
                break
            try:
                results, _blocked, _slot_map = await asyncio.wait_for(
                    search(query, member_ctx, per_member_top_k),
                    timeout=remaining,
                )
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, Exception) as exc:
                logger.debug("[MemoryCompanion] scoped query search skipped: %s", type(exc).__name__)
                continue
            for item in results or ():
                memory = getattr(item, "memory", None)
                memory_id = _clean(getattr(memory, "id", ""), 120)
                if not memory_id:
                    continue
                try:
                    score = float(getattr(item, "score", 0.0) or 0.0)
                except (TypeError, ValueError):
                    score = 0.0
                if memory_id not in scored or score > scored[memory_id]:
                    scored[memory_id] = score
        ranked = sorted(scored.items(), key=lambda pair: (-pair[1], pair[0]))
        return [memory_id for memory_id, _score in ranked[: min(32, max(limit * 2, 12))]]

    @staticmethod
    def _compose_query_records(
        *,
        core_records: list[Any],
        matched_records: list[Any],
        recent_records: list[Any],
        limit: int,
    ) -> list[Any]:
        """Balance core memories, query-relevant recalls, and recent private continuity."""
        if limit <= 0:
            return []
        selected: list[Any] = []
        seen: set[str] = set()

        def append_item(record: Any) -> bool:
            record_id = _clean(getattr(record, "id", ""), 120)
            if not record_id or record_id in seen or len(selected) >= limit:
                return False
            seen.add(record_id)
            selected.append(record)
            return True

        core_quota = min(2, max(1, limit // 4)) if limit >= 2 else 0
        for record in core_records[:core_quota]:
            append_item(record)

        matched_ids = {_clean(getattr(record, "id", ""), 120) for record in matched_records}
        recent_only = [
            record for record in recent_records
            if _clean(getattr(record, "id", ""), 120) not in seen
            and _clean(getattr(record, "id", ""), 120) not in matched_ids
        ]
        continuity_reserve = 0
        if recent_only:
            if limit >= 4:
                continuity_reserve = min(2, len(recent_only))
            elif limit >= 3:
                continuity_reserve = 1

        topic_cap = max(len(selected), limit - continuity_reserve)
        deferred_matched: list[Any] = []
        for record in matched_records:
            if len(selected) < topic_cap:
                append_item(record)
            else:
                deferred_matched.append(record)

        for record in recent_records:
            if len(selected) >= limit:
                break
            append_item(record)

        for record in deferred_matched:
            if len(selected) >= limit:
                break
            append_item(record)

        return selected

    async def _authorized_records(self, request, *, limit, query: str = ""):
        """Resolve opaque host authority; never trust member IDs supplied in JSON."""
        if not isinstance(request, Mapping) or request.get("purpose") != ("recall" if limit else "summary"):
            raise ValueError("memory_read_authorization_required")
        authorize, config, scope = self._authorize_scope(request)
        service = self._service
        store = getattr(service, "store", None)
        reader = getattr(store, "read_authorized_linked_memories", None)
        if not callable(reader):
            raise ValueError("scoped_memory_reader_unavailable")
        clean_query = _clean(query, 1000)
        contexts: dict[str, SessionContext] = {}
        if limit:
            # The host attests each native session. Use the same original scope
            # for ordinary recall, query ranking, and filtering the selected rows.
            for member in scope["members"]:
                identity = member["memory_identity"]
                ctx = SessionContext(
                    scope="private", session_id=member["session_id"],
                    user_id=member["native_account_id"],
                    platform=identity.get("platform_name") or member["platform"],
                    bot_id=identity["owner_bot_id"], persona_id=scope["persona_id"],
                    message_text=clean_query, strict_session_only=True,
                )
                if service._scope_feature_enabled(ctx, "recall"):
                    contexts[ctx.session_id] = ctx
                elif ctx.user_id == scope["reader_user_id"]:
                    return {"records": []}
            if not contexts:
                return {"records": []}
        matched_raw: dict[str, Any] | None = None
        if clean_query and limit > 0:
            by_ids_reader = getattr(store, "read_authorized_linked_memories_by_ids", None)
            if callable(by_ids_reader):
                candidate_ids = await self._search_authorized_candidate_ids(list(contexts.values()), clean_query, limit=limit)
                core_quota = min(2, max(1, limit // 4)) if limit >= 2 else 0
                if candidate_ids or core_quota > 0:
                    matched_raw = await by_ids_reader(
                        scope,
                        candidate_ids,
                        include_core_limit=core_quota,
                    )
        raw = await reader(scope, limit=limit)
        if contexts:
            engine = service._retrieval_validation_engine()
            candidate_lists = [(raw, "records")]
            if matched_raw is not None:
                candidate_lists.extend(((matched_raw, "records"), (matched_raw, "core_records")))
            all_candidates = {row.id: row for result, key in candidate_lists for row in result[key]}
            allowed: set[str] = set()
            for session_id, ctx in contexts.items():
                candidates = [row for row in all_candidates.values() if row.session_id == session_id
                              and evaluate_memory_lifecycle(row, ctx).eligible]
                if candidates:
                    visible, _ = await engine.filter_visible_candidates(
                        candidates, ctx, reason="companion_external_memory", include_core_memory=matched_raw is not None,
                    )
                    allowed.update(item.memory.id for item in visible)
            for result, key in candidate_lists:
                result[key] = [row for row in result[key] if row.id in allowed]
        revision = await store.memory_revision()
        source_revision = await store.source_revision()
        if (str(raw.get("memory_revision")) != revision
                or raw.get("source_revision") != source_revision):
            raise ValueError("memory_read_snapshot_changed")
        if matched_raw is not None and (
            str(matched_raw.get("memory_revision")) != revision
            or matched_raw.get("source_revision") != source_revision
        ):
            raise ValueError("memory_read_snapshot_changed")
        if not config.bool("private_companion_bridge.enabled", True):
            raise ValueError("bridge_disabled")
        if authorize(request) != scope:
            raise ValueError("memory_read_authorization_changed")
        if matched_raw is None:
            return raw
        composed = self._compose_query_records(
            core_records=list(matched_raw.get("core_records") or ()),
            matched_records=list(matched_raw.get("records") or ()),
            recent_records=list(raw.get("records") or ()),
            limit=limit,
        )
        provenance = {**(raw.get("provenance") or {}), **(matched_raw.get("provenance") or {})}
        return {
            **raw,
            "records": composed,
            "provenance": provenance,
        }

    async def _read(self, request: Any) -> dict[str, Any]:
        payload = request if isinstance(request, Mapping) else {}
        limit = _int(payload.get("limit"), 8, 1, 20)
        max_chars = _int(payload.get("max_chars"), 2400, 0, 20000)
        if not max_chars:
            return {"items": []}
        query = _clean(payload.get("query"), 1000)
        try:
            raw = await self._authorized_records(request, limit=limit, query=query)
        except Exception as exc:
            logger.debug("[MemoryCompanion] scoped recall unavailable: %s", type(exc).__name__)
            return {"items": [], "reason": "memory_read_authorization_unavailable"}
        records = raw.get("records") if isinstance(raw, Mapping) else None
        if not isinstance(records, (list, tuple)):
            return {"items": []}
        items, used = [], 0
        for record in records:
            content = record.content.strip()
            if not content or used + len(content) > max_chars:
                continue
            used += len(content)
            provenance = raw.get("provenance", {}).get(record.id, {})
            items.append({"id": _clean(record.id, 120), "content": content,
                "occurred_at": _clean(record.occurred_at or record.created_at, 40),
                "source": "memory_companion", "source_session_id": record.session_id,
                "source_user_id": provenance.get("user_id") or (
                    record.subject.id if record.subject.kind == "user" else record.object.id),
                "source_bot_id": provenance.get("owner_bot_id", record.owner_bot_id),
                "source_original_bot_id": record.owner_bot_id})
        return {"items": items}

    async def _summary(self, request: Any) -> dict[str, Any]:
        try:
            raw = await self._authorized_records(request, limit=0)
            category = self._service._user_memory_category
            counts = {key: 0 for key in (*SUMMARY_CATEGORIES, "total")}
            for memory_type, count in raw["type_counts"].items():
                counts[category(memory_type)] += count
                counts["total"] += count
            return {"state": "ready", "ok": True, "counts": counts}
        except Exception as exc:
            logger.debug("[MemoryCompanion] scoped summary unavailable: %s", type(exc).__name__)
            return {"state": "unavailable", "ok": False, "reason": "memory_read_authorization_unavailable"}


__all__ = ["CompanionMemoryLinkage", "PROVIDER_ID", "PROVIDER_API_VERSION", "REGISTRY_ATTRIBUTE"]
