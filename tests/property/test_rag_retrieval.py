# 属性测试：RAG 检索数量约束（属性 6）
# 对于任意异常检测请求，RAG 应检索至少 3 个相关医疗知识片段（除非知识库不足）。
from typing import List

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fine_grained_anomaly.rag import RAGIntegrationService, RetrievalResult
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk


def _mock_store_returning(n: int) -> object:
    class MockStore:
        def search(self, query_vector: List[float], top_k: int = 5) -> List[dict]:
            return [
                {"content": f"chunk_{i}", "score": 0.9 - i * 0.1, "metadata": {}}
                for i in range(min(n, top_k))
            ]
    return MockStore()


def _mock_processor() -> object:
    class MockProc:
        def process_query(self, query: str) -> List[float]:
            return [0.1] * 384
    return MockProc()


@given(n_chunks=st.integers(min_value=0, max_value=5))
@settings(max_examples=20)
def test_property_6_rag_retrieval_count_or_insufficient(n_chunks: int) -> None:
    """
    Feature: fine-grained-anomaly-detection
    Property 6: RAG 检索数量约束。
    当 Mock 返回 n 条时：若 n >= 3，insufficient_results 应为 False；若 n < 3，应为 True。
    """
    store = _mock_store_returning(n_chunks)
    proc = _mock_processor()
    service = RAGIntegrationService(
        store, proc, top_k=5, min_chunks_for_sufficiency=3
    )
    result = service.retrieve_medical_knowledge("任意查询", top_k=5)
    assert isinstance(result, RetrievalResult)
    assert len(result.chunks) <= 5
    if n_chunks >= 3:
        assert result.insufficient_results is False
    else:
        assert result.insufficient_results is True
