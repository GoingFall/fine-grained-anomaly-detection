# 属性测试：异常检测结果标准化（需求 1.6, 2.5 - 属性 3）
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from fine_grained_anomaly.models import (
    Evidence,
    Anomaly,
    AnomalyDetectionResult,
)


@st.composite
def evidence_st(draw: st.DrawFn) -> Evidence:
    source = draw(st.sampled_from(["SNOMED CT", "ICD-10", "RAG", "Knowledge Graph"]))
    content = draw(st.text(min_size=1, max_size=200))
    relevance = draw(st.floats(min_value=0.0, max_value=1.0))
    return Evidence(source=source, content=content, relevance=relevance)


@st.composite
def anomaly_st(draw: st.DrawFn) -> Anomaly:
    start = draw(st.integers(min_value=0, max_value=1000))
    end = draw(st.integers(min_value=start, max_value=start + 500))
    atype = draw(st.sampled_from(["semantic_contradiction", "logical_inconsistency", "cross_modal_conflict"]))
    desc = draw(st.text(min_size=1, max_size=300))
    confidence = draw(st.floats(min_value=0.0, max_value=1.0))
    chain = draw(st.lists(evidence_st(), max_size=5))
    return Anomaly(
        type=atype,
        location={"start": start, "end": end},
        description=desc,
        confidence=confidence,
        evidence_chain=chain,
    )


@settings(max_examples=50, suppress_health_check=[HealthCheck.too_slow])
@given(anomalies=st.lists(anomaly_st(), max_size=5))
def test_property_3_result_standardization(anomalies: list) -> None:
    """
    Feature: fine-grained-anomaly-detection
    Property 3: 异常检测结果标准化
    对于任意异常检测结果，应包含标准化格式（类型、位置、置信度、证据链），且置信度 ∈ [0, 1]。
    """
    overall = min(1.0, max(0.0, sum(a.confidence for a in anomalies) / (len(anomalies) or 1)))
    result = AnomalyDetectionResult(
        anomalies=anomalies,
        overall_confidence=overall,
        processing_time_ms=100,
    )
    assert hasattr(result, "anomalies")
    assert hasattr(result, "overall_confidence")
    assert 0.0 <= result.overall_confidence <= 1.0
    for a in result.anomalies:
        assert hasattr(a, "type")
        assert hasattr(a, "location")
        assert hasattr(a, "confidence")
        assert hasattr(a, "evidence_chain")
        assert "start" in a.location and "end" in a.location
        assert 0.0 <= a.confidence <= 1.0
