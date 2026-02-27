"""
语义矛盾检测器（Stub 版）：流程为 实体提取 → RAG 检索 → NLI 判断 → 证据链。
BioMistral 使用协议注入，当前为 Stub；并辅以规则示例使典型案例可测。需求：1.1, 2.1-2.5。
"""
import re
import logging
from typing import List

from fine_grained_anomaly.models.schemas import Anomaly, Evidence
from fine_grained_anomaly.rag import RAGIntegrationService, RetrievalResult
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk
from fine_grained_anomaly.ml import MedicalNLPProtocol

logger = logging.getLogger(__name__)

# 规则示例：典型矛盾短语对（症状 vs 体征），用于 Stub 下可测。来自 registry 示例。
RULE_BASED_PAIRS = [
    (r"胸痛", r"心肺听诊正常"),
    (r"发热", r"体温.*正常"),
    (r"头痛", r"神经系统检查未见异常"),
]


class SemanticContradictionDetector:
    """检测报告中的语义矛盾（如症状与体征矛盾）。"""

    def __init__(
        self,
        rag_service: RAGIntegrationService,
        medical_nlp: MedicalNLPProtocol,
        contradiction_threshold: float = 0.6,
    ):
        self.rag_service = rag_service
        self.medical_nlp = medical_nlp
        self.contradiction_threshold = contradiction_threshold

    def detect(self, text: str) -> List[Anomaly]:
        """
        执行检测：提取实体 → RAG 检索 → NLI 判断 → 生成证据链。
        Stub 下主要依赖规则示例与 RAG 证据链结构。
        """
        anomalies: List[Anomaly] = []
        # 1) 实体提取（Stub 常返回空）
        entities = self.medical_nlp.extract_entities(text)
        query = text
        if entities:
            query = " ".join(entities)
        # 2) RAG 检索
        rag_result = self.rag_service.retrieve_medical_knowledge(query, top_k=3)
        evidence_chain = self._chunks_to_evidence(rag_result.chunks)
        # 若检索不足，可降低后续置信度（此处仅记录）
        if rag_result.insufficient_results:
            logger.warning("语义矛盾检测 RAG 结果不足，置信度将受影响")
        # 3) NLI 判断（Stub 返回 0）
        # 4) 规则示例：典型矛盾对
        for left_pat, right_pat in RULE_BASED_PAIRS:
            if re.search(left_pat, text) and re.search(right_pat, text):
                start = 0
                end = min(50, len(text))
                anomalies.append(
                    Anomaly(
                        type="semantic_contradiction",
                        location={"start": start, "end": end},
                        description=f"报告中存在语义矛盾（规则匹配：{left_pat} 与 {right_pat}）",
                        confidence=0.7 if rag_result.chunks else 0.5,
                        evidence_chain=evidence_chain,
                        metadata={"rule": "rule_based_pair"},
                    )
                )
                break
        # 若 NLI 分数高也可追加（Stub 下不触发）
        return anomalies

    def _chunks_to_evidence(self, chunks: List[KnowledgeChunk]) -> List[Evidence]:
        return [c.to_evidence() for c in chunks]
