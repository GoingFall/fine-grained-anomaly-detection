# 单元测试：语义矛盾检测器（Mock RAG + Stub NLP）。任务 2.6。
from unittest.mock import MagicMock

import pytest

from fine_grained_anomaly.detectors import SemanticContradictionDetector
from fine_grained_anomaly.rag import RAGIntegrationService, KnowledgeChunk, RetrievalResult
from fine_grained_anomaly.ml import MedicalNLPStub


def _mock_rag_service():
    rag = MagicMock(spec=RAGIntegrationService)
    rag.retrieve_medical_knowledge = MagicMock(
        return_value=RetrievalResult(
            chunks=[
                KnowledgeChunk(content="胸痛通常伴随心肺异常体征", score=0.9, source="RAG"),
            ],
            insufficient_results=False,
        )
    )
    return rag


def test_typical_contradiction_case() -> None:
    """典型矛盾案例：胸痛与心肺听诊正常 → 应返回 1 条 semantic_contradiction。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = SemanticContradictionDetector(rag, nlp)
    text = "患者主诉胸痛，心肺听诊正常。"
    result = detector.detect(text)
    assert len(result) == 1
    assert result[0].type == "semantic_contradiction"
    assert "胸痛" in result[0].description or "规则" in result[0].description
    assert result[0].evidence_chain
    assert all(hasattr(e, "source") and hasattr(e, "content") and hasattr(e, "relevance") for e in result[0].evidence_chain)


def test_edge_case_no_contradiction() -> None:
    """边缘情况：无规则匹配时返回空或低置信度。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = SemanticContradictionDetector(rag, nlp)
    text = "患者一般情况良好，未见明显异常。"
    result = detector.detect(text)
    assert isinstance(result, list)
    assert len(result) == 0


def test_evidence_chain_structure() -> None:
    """证据链应包含 source、content、relevance。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = SemanticContradictionDetector(rag, nlp)
    text = "发热，体温 36.2℃ 正常。"
    result = detector.detect(text)
    assert len(result) >= 1
    for anomaly in result:
        for ev in anomaly.evidence_chain:
            assert ev.source
            assert ev.content is not None
            assert 0 <= ev.relevance <= 1


def test_fuzzy_phrase_rule_based() -> None:
    """规则匹配：头痛 + 神经系统检查未见异常。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = SemanticContradictionDetector(rag, nlp)
    text = "诉头痛剧烈，神经系统检查未见异常。"
    result = detector.detect(text)
    assert len(result) == 1
    assert result[0].type == "semantic_contradiction"
