# 单元测试：核心数据类
import pytest
from fine_grained_anomaly.models import (
    Evidence,
    Anomaly,
    AnomalyDetectionResult,
    Hallucination,
    VERITASScore,
    HallucinationDetectionResult,
)


def test_evidence_relevance_bounds() -> None:
    Evidence(source="RAG", content="x", relevance=0.5)
    with pytest.raises(ValueError, match="relevance"):
        Evidence(source="RAG", content="x", relevance=1.5)


def test_anomaly_confidence_bounds() -> None:
    Anomaly(
        type="semantic_contradiction",
        location={"start": 0, "end": 10},
        description="d",
        confidence=0.8,
    )
    with pytest.raises(ValueError, match="confidence"):
        Anomaly(
            type="x",
            location={"start": 0, "end": 10},
            description="d",
            confidence=-0.1,
        )


def test_anomaly_detection_result_defaults() -> None:
    r = AnomalyDetectionResult()
    assert r.anomalies == []
    assert r.overall_confidence == 0.0
    assert r.processing_time_ms == 0


def test_veritas_score_bounds() -> None:
    VERITASScore(0.5, 0.5, 0.5, 0.5)
    with pytest.raises(ValueError, match="factual_accuracy"):
        VERITASScore(1.1, 0, 0, 0)


def test_hallucination_detection_result_default_veritas() -> None:
    r = HallucinationDetectionResult(processing_time_ms=100)
    assert r.veritas_score.overall == 0.0
    assert r.processing_time_ms == 100
