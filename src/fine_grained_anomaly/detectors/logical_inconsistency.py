"""
逻辑不一致检测器（基础版，Stub）：提取症状/诊断 → RAG 检索诊断规则 → 比对偏差 → 证据链。
不含知识图谱（阶段 3）；BioMistral 用协议 Stub。需求：1.2, 2.1-2.5。
"""
import re
import logging
from typing import List

from fine_grained_anomaly.models.schemas import Anomaly, Evidence
from fine_grained_anomaly.rag import RAGIntegrationService
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk
from fine_grained_anomaly.ml import MedicalNLPProtocol

logger = logging.getLogger(__name__)

# 规则示例：症状/体征与诊断不符的典型表述（来自 registry）。
RULE_BASED_INCONSISTENCY = [
    (r"血压\s*正常|血压\s*\d+/\d+", r"高血压|诊断.*高血压"),
    (r"血糖\s*正常", r"糖尿病|诊断.*糖尿病"),
    (r"心电图\s*正常", r"心肌梗死|诊断.*心肌梗死"),
]


class LogicalInconsistencyDetector:
    """检测诊断结论与症状体征的逻辑不一致。"""

    def __init__(
        self,
        rag_service: RAGIntegrationService,
        medical_nlp: MedicalNLPProtocol,
    ):
        self.rag_service = rag_service
        self.medical_nlp = medical_nlp

    def detect(self, text: str) -> List[Anomaly]:
        """
        执行检测：提取症状/诊断 → RAG 检索 → 比对偏差 → 证据链。
        Stub 下依赖规则示例与 RAG 证据。
        """
        anomalies: List[Anomaly] = []
        symptoms, diagnosis_list = self.medical_nlp.extract_symptoms_diagnosis(text)
        query = text
        if symptoms or diagnosis_list:
            query = " ".join(symptoms + diagnosis_list)
        rag_result = self.rag_service.retrieve_medical_knowledge(query, top_k=3)
        evidence_chain = [c.to_evidence() for c in rag_result.chunks]
        if rag_result.insufficient_results:
            logger.warning("逻辑不一致检测 RAG 结果不足")
        for symptom_pat, diag_pat in RULE_BASED_INCONSISTENCY:
            if re.search(symptom_pat, text) and re.search(diag_pat, text):
                start = 0
                end = min(80, len(text))
                anomalies.append(
                    Anomaly(
                        type="logical_inconsistency",
                        location={"start": start, "end": end},
                        description="报告中诊断与症状/体征逻辑不一致（规则匹配）",
                        confidence=0.7 if rag_result.chunks else 0.5,
                        evidence_chain=evidence_chain,
                        metadata={"rule": "rule_based_inconsistency"},
                    )
                )
                break
        return anomalies
