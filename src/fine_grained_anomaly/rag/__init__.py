# RAG 集成与医疗知识检索。复用主项目 VectorStore 与 DocumentProcessor 时由调用方注入。
from fine_grained_anomaly.rag.knowledge_chunk import KnowledgeChunk, RetrievalResult
from fine_grained_anomaly.rag.service import RAGIntegrationService

__all__ = ["KnowledgeChunk", "RetrievalResult", "RAGIntegrationService"]
