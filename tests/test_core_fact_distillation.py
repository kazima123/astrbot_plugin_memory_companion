"""Core blocks must contain full facts, never clipped subjective prose."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from core.models import EntityRef, MemoryRecord
from .test_source_query import service

@pytest.mark.asyncio
async def test_diaries_and_conversation_are_not_always_on_facts(service):
    service.list_core_memory_blocks=AsyncMock(return_value=[])
    service.store.list_memories=AsyncMock(return_value=[SimpleNamespace(memory_type=t)
        for t in ('persona_life','conversation_summary','self_action','proactive_message')])
    service.save_core_memory_block=AsyncMock()
    result=await service.auto_distill_core_memory()
    assert result['created']==0
    service.save_core_memory_block.assert_not_awaited()

@pytest.mark.asyncio
async def test_complete_fact_tail_survives_distillation(service):
    text = '明确的长期规则：' + '需保留的完整条件，' * 350 + '仅在用户明确请求时适用。'
    oversized = '另一条明确的规则：' + '不能截断的条件，' * 300
    for index, content in enumerate((text, oversized, '简短且完整的规则。')):
        await service.store.insert_memory(MemoryRecord(
            id=f'fact-{index}', memory_type='rule', scope='global', platform='qq',
            owner_bot_id='account', subject=EntityRef.bot_self('account'), visibility='bot_self',
            lifecycle='stable_memory', review_status='manual', salience=.95 - index * .05,
            content=content,
        ))

    result = await service.auto_distill_core_memory()
    assert result['created'] == 1
    saved, = await service.store.list_core_memories()
    assert saved.content == f'{text}；简短且完整的规则。'
    assert [ref['id'] for ref in saved.metadata['core_source_refs']] == ['fact-0', 'fact-2']


@pytest.mark.asyncio
async def test_full_block_rotates_in_a_new_fact_without_clipping_or_rewriting(service):
    first = MemoryRecord(
        id='dominant', memory_type='rule', scope='global', platform='qq', owner_bot_id='account',
        subject=EntityRef.bot_self('account'), visibility='bot_self', lifecycle='stable_memory',
        review_status='manual', salience=.95, content='高' * 2000,
    )
    await service.store.insert_memory(first)
    await service.store.insert_memory(replace(first, id='older', salience=.8, content='早' * 1999, content_fingerprint=''))
    await service.auto_distill_core_memory()
    saved, = await service.store.list_core_memories()
    assert len(saved.content) == 4000

    await service.store.insert_memory(replace(first, id='latest', salience=.99, content='新' * 150, content_fingerprint=''))
    assert (await service.auto_distill_core_memory())['updated'] == 1
    rotated, = await service.store.list_core_memories()
    assert rotated.content == f'{first.content}；' + '新' * 150
    assert [ref['id'] for ref in rotated.metadata['core_source_refs']] == ['dominant', 'latest']
    assert (await service.auto_distill_core_memory())['updated'] == 0
