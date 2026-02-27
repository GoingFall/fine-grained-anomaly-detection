"""
配置加载与验证。支持从 YAML 加载、环境变量占位符替换（如 ${NEO4J_PASSWORD}）、必填项与范围校验。
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, field_validator


def _substitute_env(value: Any) -> Any:
    """递归将字符串中的 ${VAR} 替换为环境变量值。"""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")
        return pattern.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _substitute_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_substitute_env(v) for v in value]
    return value


class DetectionConfig(BaseModel):
    """检测开关与阈值。"""
    enabled_types: list[str]
    confidence_threshold: float
    timeout_seconds: int

    @field_validator("confidence_threshold")
    @classmethod
    def confidence_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence_threshold 必须在 [0, 1] 范围内")
        return v

    @field_validator("timeout_seconds")
    @classmethod
    def timeout_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("timeout_seconds 必须大于 0")
        return v


class BiomistralConfig(BaseModel):
    path: str
    quantization: str  # int8 | fp16 | fp32
    device: str = "cuda"

    @field_validator("quantization")
    @classmethod
    def quantization_allowed(cls, v: str) -> str:
        if v not in ("int8", "fp16", "fp32"):
            raise ValueError("quantization 必须为 int8 | fp16 | fp32")
        return v


class FAPromptConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/FAPrompt"


class ModelsConfig(BaseModel):
    biomistral: BiomistralConfig
    faprompt: FAPromptConfig


class MilvusConfig(BaseModel):
    host: str = "localhost"
    port: int = 19530
    collection: str = "medical_documents"


class RAGConfig(BaseModel):
    milvus: MilvusConfig
    top_k: int = 3
    min_relevance: float = 0.5

    @field_validator("min_relevance")
    @classmethod
    def relevance_in_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("min_relevance 必须在 [0, 1] 范围内")
        return v


class Neo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = ""


class KnowledgeGraphConfig(BaseModel):
    neo4j: Neo4jConfig
    max_depth: int = 3
    max_nodes: int = 100
    query_timeout: int = 5

    @field_validator("max_nodes")
    @classmethod
    def max_nodes_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("max_nodes 必须大于 0")
        return v

    @field_validator("query_timeout")
    @classmethod
    def query_timeout_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("query_timeout 必须大于 0")
        return v


class AgentSkillConfig(BaseModel):
    trigger_keywords: list[str]


class AgentConfig(BaseModel):
    anomaly_skill: AgentSkillConfig
    hallucination_skill: AgentSkillConfig


class PrivacyConfig(BaseModel):
    enable_pii_removal: bool = True
    encrypt_storage: bool = True
    log_sensitive_info: bool = False


class PerformanceConfig(BaseModel):
    batch_size: int = 10
    enable_cache: bool = True
    log_metrics: bool = True

    @field_validator("batch_size")
    @classmethod
    def batch_size_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("batch_size 必须大于 0")
        return v


class AnomalyDetectionConfig(BaseModel):
    """根配置模型。"""
    detection: DetectionConfig
    models: ModelsConfig
    rag: RAGConfig
    knowledge_graph: KnowledgeGraphConfig
    agent: AgentConfig
    privacy: PrivacyConfig
    performance: PerformanceConfig


def load_config(config_path: Optional[str] = None) -> AnomalyDetectionConfig:
    """
    从 YAML 文件加载配置，替换环境变量占位符并验证。

    Args:
        config_path: 配置文件路径。若为 None，则使用模块 config 目录下的 anomaly_detection.yaml。

    Returns:
        验证后的配置对象。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 配置文件为空或验证失败。
    """
    if config_path is None:
        base = Path(__file__).resolve().parent.parent.parent.parent  # 到 experiments/fine_grained_anomaly
        config_path = str(base / "config" / "anomaly_detection.yaml")
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError("配置文件为空")
    data = _substitute_env(data)
    return AnomalyDetectionConfig.model_validate(data)
