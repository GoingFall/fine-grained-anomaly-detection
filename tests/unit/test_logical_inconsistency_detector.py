# 单元测试：逻辑不一致检测器（Mock RAG + Stub）。任务 2.8。
from unittest.mock import MagicMock

from fine_grained_anomaly.detectors import LogicalInconsistencyDetector
from fine_grained_anomaly.rag import RAGIntegrationService, KnowledgeChunk, RetrievalResult
from fine_grained_anomaly.ml import MedicalNLPStub


def _mock_rag_service():
    rag = MagicMock(spec=RAGIntegrationService)
    rag.retrieve_medical_knowledge = MagicMock(
        return_value=RetrievalResult(
            chunks=[
                KnowledgeChunk(content="高血压诊断需血压升高", score=0.85, source="RAG"),
            ],
            insufficient_results=False,
        )
    )
    return rag


def test_typical_inconsistency_case() -> None:
    """典型案例：血压正常但诊断高血压 → logical_inconsistency。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = LogicalInconsistencyDetector(rag, nlp)
    text = "血压 120/80 mmHg 正常，诊断高血压。"
    result = detector.detect(text)
    assert len(result) == 1
    assert result[0].type == "logical_inconsistency"
    assert result[0].evidence_chain


def test_edge_case_no_diagnosis() -> None:
    """边缘情况：无诊断或无症状，不崩溃、返回空。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = LogicalInconsistencyDetector(rag, nlp)
    text = "患者一般情况可。"
    result = detector.detect(text)
    assert isinstance(result, list)
    assert len(result) == 0


def test_blood_sugar_diabetes_rule() -> None:
    """规则：血糖正常 + 诊断糖尿病。"""
    rag = _mock_rag_service()
    nlp = MedicalNLPStub()
    detector = LogicalInconsistencyDetector(rag, nlp)
    text = "血糖正常，诊断 2 型糖尿病。"
    result = detector.detect(text)
    assert len(result) == 1
    assert result[0].type == "logical_inconsistency"
