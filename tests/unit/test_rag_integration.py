# 单元测试：RAG 集成服务。使用 Mock VectorStore/DocumentProcessor，不依赖真实 Milvus。
# 需求：tasks 2.2；属性 6（RAG 至少 3 个片段除非知识库不足）；2.2.3 SNOMED/ICD-10 查询；2.2.4 检索不足处理。
import logging
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from fine_grained_anomaly.rag import KnowledgeChunk, RetrievalResult, RAGIntegrationService
from fine_grained_anomaly.rag.service import DEFAULT_MIN_CHUNKS


def _make_mock_vector_store(return_chunks: List[Dict[str, Any]]) -> MagicMock:
    store = MagicMock()
    store.search = MagicMock(return_value=return_chunks)
    return store


def _make_mock_document_processor() -> MagicMock:
    proc = MagicMock()
    proc.process_query = MagicMock(return_value=[0.1] * 384)  # 384 维占位向量
    return proc


def test_retrieve_medical_knowledge_returns_at_least_three_chunks_when_available() -> None:
    """属性 6：当 Mock 返回 ≥3 条时，服务应返回足够结果且 insufficient_results=False。"""
    chunks = [
        {"content": "胸痛常见于心血管疾病", "score": 0.9, "metadata": {}},
        {"content": "心肺听诊异常体征", "score": 0.85, "metadata": {}},
        {"content": "心肌梗死诊断标准", "score": 0.8, "metadata": {}},
    ]
    store = _make_mock_vector_store(chunks)
    proc = _make_mock_document_processor()
    service = RAGIntegrationService(store, proc, top_k=3, min_relevance=0.5)
    result = service.retrieve_medical_knowledge("胸痛 听诊", top_k=3)
    assert len(result.chunks) >= 3
    assert result.insufficient_results is False
    for c in result.chunks:
        assert isinstance(c, KnowledgeChunk)
        assert c.source == "RAG"
        assert 0 <= c.score <= 1


def test_retrieve_medical_knowledge_insufficient_results_warning() -> None:
    """2.2.4：检索结果不足时 insufficient_results=True，并会打 warning（通过 caplog 可选验证）。"""
    chunks = [{"content": "仅一条", "score": 0.9, "metadata": {}}]
    store = _make_mock_vector_store(chunks)
    proc = _make_mock_document_processor()
    service = RAGIntegrationService(store, proc, top_k=3, min_chunks_for_sufficiency=DEFAULT_MIN_CHUNKS)
    result = service.retrieve_medical_knowledge("任意查询", top_k=3)
    assert len(result.chunks) == 1
    assert result.insufficient_results is True


def test_retrieve_with_snomed_ct_query_format_and_return_type() -> None:
    """2.2.3：SNOMED CT 查询应构造包含术语的查询文本，返回 List[str]。"""
    store = _make_mock_vector_store([
        {"content": "Chest pain SNOMED 29857009", "score": 0.88, "metadata": {}},
    ])
    proc = _make_mock_document_processor()
    service = RAGIntegrationService(store, proc, top_k=3)
    texts = service.retrieve_with_snomed_ct("Chest pain")
    assert isinstance(texts, list)
    assert all(isinstance(t, str) for t in texts)
    # 内部会调用 process_query("SNOMED CT Chest pain")
    proc.process_query.assert_called()
    call_args = proc.process_query.call_args[0][0]
    assert "SNOMED CT" in call_args
    assert "Chest pain" in call_args


def test_retrieve_with_icd10_query_format_and_return_type() -> None:
    """2.2.3：ICD-10 查询应构造包含诊断的查询文本，返回 List[str]。"""
    store = _make_mock_vector_store([
        {"content": "I10 原发性高血压", "score": 0.85, "metadata": {}},
    ])
    proc = _make_mock_document_processor()
    service = RAGIntegrationService(store, proc, top_k=3)
    texts = service.retrieve_with_icd10("I10")
    assert isinstance(texts, list)
    assert all(isinstance(t, str) for t in texts)
    call_args = proc.process_query.call_args[0][0]
    assert "ICD-10" in call_args
    assert "I10" in call_args


def test_knowledge_chunk_to_evidence() -> None:
    """KnowledgeChunk 可转为 Evidence，relevance 在 [0,1]。"""
    chunk = KnowledgeChunk(content="某知识", score=0.9, source="RAG", metadata={})
    ev = chunk.to_evidence()
    assert ev.source == "RAG"
    assert ev.content == "某知识"
    assert 0 <= ev.relevance <= 1


def test_retrieval_result_dataclass() -> None:
    """RetrievalResult 结构。"""
    r = RetrievalResult(chunks=[], insufficient_results=True)
    assert r.insufficient_results is True
    assert len(r.chunks) == 0


def test_retrieve_filters_by_min_relevance() -> None:
    """低于 min_relevance 的结果应被过滤掉。"""
    chunks = [
        {"content": "高相关", "score": 0.8, "metadata": {}},
        {"content": "低相关", "score": 0.3, "metadata": {}},
    ]
    store = _make_mock_vector_store(chunks)
    proc = _make_mock_document_processor()
    service = RAGIntegrationService(store, proc, min_relevance=0.5)
    result = service.retrieve_medical_knowledge("查询", top_k=5)
    assert len(result.chunks) == 1
    assert result.chunks[0].content == "高相关"


@pytest.mark.skip(reason="依赖真实 Milvus 连接，无算力/环境时跳过。tasks 2.2.2")
def test_milvus_connection_real() -> None:
    """2.2.2：真实 Milvus 连接测试（需本地 Milvus，默认跳过）。"""
    pass
