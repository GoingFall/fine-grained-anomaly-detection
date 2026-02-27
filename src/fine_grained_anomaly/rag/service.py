"""
RAG 集成服务：医疗知识检索、SNOMED CT/ICD-10 标准化查询。
复用主项目 VectorStore 与 DocumentProcessor（由调用方注入）。需求：3.1-3.5。
"""

import json
import logging
from typing import Any, Dict, List, Optional, Protocol

from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk, RetrievalResult
from fine_grained_anomaly.anomaly_types.registry import ANOMALY_TYPE_MEDICAL_MAPPING

logger = logging.getLogger(__name__)

# 最小期望检索条数（需求 3.2：至少 3 个知识片段，除非知识库不足）
DEFAULT_MIN_CHUNKS = 3


class VectorStoreProtocol(Protocol):
    """向量存储接口：与主项目 VectorStore.search 兼容。"""

    def search(self, query_vector: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        ...


class DocumentProcessorProtocol(Protocol):
    """文档处理器接口：与主项目 DocumentProcessor.process_query 兼容。"""

    def process_query(self, query: str) -> List[float]:
        ...


class RAGIntegrationService:
    """
    封装 RAG 检索逻辑，提供医疗知识检索与 SNOMED CT/ICD-10 标准化查询。
    调用方需注入主项目的 VectorStore 与 DocumentProcessor 实例。
    """

    def __init__(
        self,
        vector_store: VectorStoreProtocol,
        document_processor: DocumentProcessorProtocol,
        top_k: int = 3,
        min_relevance: float = 0.5,
        min_chunks_for_sufficiency: int = DEFAULT_MIN_CHUNKS,
    ):
        self.vector_store = vector_store
        self.document_processor = document_processor
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.min_chunks_for_sufficiency = min_chunks_for_sufficiency

    def retrieve_medical_knowledge(
        self,
        query: str,
        top_k: Optional[int] = None,
        knowledge_types: Optional[List[str]] = None,
    ) -> RetrievalResult:
        """
        检索医疗知识。使用 document_processor 将 query 向量化后调用 vector_store.search。
        knowledge_types 保留用于后续按类型过滤（当前实现不过滤）。
        """
        k = top_k if top_k is not None else self.top_k
        try:
            query_vector = self.document_processor.process_query(query)
        except Exception as e:
            logger.error("查询向量化失败: %s", e)
            return RetrievalResult(chunks=[], insufficient_results=True)
        try:
            raw = self.vector_store.search(query_vector, top_k=k)
        except Exception as e:
            logger.error("向量检索失败: %s", e)
            return RetrievalResult(chunks=[], insufficient_results=True)
        chunks: List[KnowledgeChunk] = []
        for item in raw:
            score = float(item.get("score", 0.0))
            if score < self.min_relevance:
                continue
            content = item.get("content") or ""
            meta = item.get("metadata")
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta) if meta else {}
                except json.JSONDecodeError:
                    meta = {"raw": meta}
            elif meta is None:
                meta = {}
            chunks.append(
                KnowledgeChunk(
                    content=content,
                    score=score,
                    source="RAG",
                    metadata=meta,
                )
            )
        insufficient = len(chunks) < self.min_chunks_for_sufficiency
        if insufficient:
            logger.warning(
                "RAG 检索结果不足：期望至少 %d 条，实际 %d 条；置信度应降低。",
                self.min_chunks_for_sufficiency,
                len(chunks),
            )
        return RetrievalResult(chunks=chunks, insufficient_results=insufficient)

    def retrieve_with_snomed_ct(self, concept: str) -> List[str]:
        """使用 SNOMED CT 术语标准化查询，返回知识内容字符串列表。"""
        # 构造标准化查询：概念名或 code，便于向量检索匹配
        query = f"SNOMED CT {concept}"
        result = self.retrieve_medical_knowledge(query, top_k=self.top_k)
        return [c.content for c in result.chunks]

    def retrieve_with_icd10(self, diagnosis: str) -> List[str]:
        """使用 ICD-10 编码关联诊断知识，返回知识内容字符串列表。"""
        query = f"ICD-10 {diagnosis}"
        result = self.retrieve_medical_knowledge(query, top_k=self.top_k)
        return [c.content for c in result.chunks]

    def retrieve_with_snomed_ct_chunks(self, concept: str) -> RetrievalResult:
        """SNOMED CT 标准化查询，返回完整 RetrievalResult（含不足标记）。"""
        query = f"SNOMED CT {concept}"
        return self.retrieve_medical_knowledge(query, top_k=self.top_k)

    def retrieve_with_icd10_chunks(self, diagnosis: str) -> RetrievalResult:
        """ICD-10 关联查询，返回完整 RetrievalResult。"""
        query = f"ICD-10 {diagnosis}"
        return self.retrieve_medical_knowledge(query, top_k=self.top_k)


def get_snomed_concepts_for_query() -> List[str]:
    """从异常类型映射中收集 SNOMED CT 的 display 与 code，供标准化查询参考。"""
    out: List[str] = []
    for mappings in ANOMALY_TYPE_MEDICAL_MAPPING.values():
        for m in mappings:
            if m.get("system") == "SNOMED CT":
                out.append(m.get("display") or "")
                out.append(m.get("code") or "")
    return [x for x in out if x]


def get_icd10_codes_for_query() -> List[str]:
    """从异常类型映射中收集 ICD-10 的 code 与 display。"""
    out: List[str] = []
    for mappings in ANOMALY_TYPE_MEDICAL_MAPPING.values():
        for m in mappings:
            if m.get("system") == "ICD-10":
                out.append(m.get("code") or "")
                out.append(m.get("display") or "")
    return [x for x in out if x]
