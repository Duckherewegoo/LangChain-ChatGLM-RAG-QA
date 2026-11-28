"""BM25 索引懒回填测试。"""

from __future__ import annotations

import pytest

from rag.container import Container
from settings import AppSettings, RetrievalSettings, KeywordSettings


def _container_with(settings: AppSettings, store, embedder) -> Container:
    container = Container(settings)
    container._vector_store = store       # 跳过 _build_vector_store
    container._embedder = embedder
    return container


def test_backfill_populates_index_from_vector_store(
    app_settings: AppSettings,
    populated_vector_store,
    fake_embedder,
) -> None:
    """首次构造索引时从 vector_store 全量回填。"""
    settings = app_settings.model_copy(
        update={
            "retrieval": app_settings.retrieval.model_copy(
                update={"keyword": KeywordSettings(enabled=True)}
            )
        }
    )
    container = _container_with(settings, populated_vector_store, fake_embedder)

    index = container._ensure_keyword_index()
    assert index is not None
    # populated_vector_store 有 3 条记录
    assert len(index._documents) == 3


def test_backfill_skipped_when_store_empty(
    app_settings: AppSettings,
    fake_vector_store,
    fake_embedder,
) -> None:
    """空库时回填跳过，索引为空但不报错。"""
    settings = app_settings.model_copy(
        update={
            "retrieval": app_settings.retrieval.model_copy(
                update={"keyword": KeywordSettings(enabled=True)}
            )
        }
    )
    container = _container_with(settings, fake_vector_store, fake_embedder)

    index = container._ensure_keyword_index()
    assert index is not None
    assert len(index._documents) == 0
