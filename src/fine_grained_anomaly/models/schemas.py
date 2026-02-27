"""
核心数据模型：异常检测与幻觉检测结果结构。

需求追溯：spec 1.1-1.6（异常类型与标准化格式）、2.5（置信度 [0,1]）、design 数据模型章节。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Evidence:
    """证据项，用于证据链。"""

    source: str  # "SNOMED CT", "ICD-10", "Knowledge Graph", "RAG"
    content: str
    relevance: float  # [0, 1]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.relevance <= 1.0:
            raise ValueError("relevance 必须在 [0, 1] 范围内")


@dataclass
class Anomaly:
    """单条异常检测结果。"""

    type: str  # semantic_contradiction, logical_inconsistency, cross_modal_conflict
    location: Dict[str, int]  # {"start": 0, "end": 20}
    description: str
    confidence: float  # [0, 1]
    evidence_chain: List[Evidence] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence 必须在 [0, 1] 范围内")


@dataclass
class AnomalyDetectionResult:
    """异常检测接口的聚合结果。"""

    anomalies: List[Anomaly] = field(default_factory=list)
    overall_confidence: float = 0.0
    processing_time_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.overall_confidence <= 1.0:
            raise ValueError("overall_confidence 必须在 [0, 1] 范围内")
        if self.processing_time_ms < 0:
            raise ValueError("processing_time_ms 不能为负")


@dataclass
class Hallucination:
    """单条幻觉检测结果。"""

    type: str  # intrinsic, extrinsic, citational, logical, behavioral
    location: Dict[str, int]  # {"start": 0, "end": 25}
    description: str
    confidence: float  # [0, 1]

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence 必须在 [0, 1] 范围内")


@dataclass
class VERITASScore:
    """VERITAS 三维忠实度评分，各维度与 overall 均为 [0, 1]。"""

    factual_accuracy: float
    contextual_consistency: float
    verifiability: float
    overall: float

    def __post_init__(self) -> None:
        for name in ("factual_accuracy", "contextual_consistency", "verifiability", "overall"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} 必须在 [0, 1] 范围内")


@dataclass
class HallucinationDetectionResult:
    """幻觉检测接口的聚合结果。"""

    hallucinations: List[Hallucination] = field(default_factory=list)
    veritas_score: VERITASScore = field(
        default_factory=lambda: VERITASScore(
            factual_accuracy=0.0,
            contextual_consistency=0.0,
            verifiability=0.0,
            overall=0.0,
        )
    )
    processing_time_ms: int = 0

    def __post_init__(self) -> None:
        if self.processing_time_ms < 0:
            raise ValueError("processing_time_ms 不能为负")
