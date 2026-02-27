# 单元测试：配置加载与验证
import os
import tempfile
from pathlib import Path

import pytest
import yaml

from fine_grained_anomaly.config import load_config


def test_load_config_from_module_default() -> None:
    # 使用实验目录下的 config/anomaly_detection.yaml
    base = Path(__file__).resolve().parent.parent.parent
    config_path = base / "config" / "anomaly_detection.yaml"
    if not config_path.exists():
        pytest.skip("config/anomaly_detection.yaml 不存在")
    os.environ.pop("NEO4J_PASSWORD", None)
    cfg = load_config(str(config_path))
    assert cfg.detection.confidence_threshold == 0.6
    assert cfg.detection.timeout_seconds == 30
    assert "semantic_contradiction" in cfg.detection.enabled_types
    assert cfg.rag.top_k == 3
    assert cfg.models.biomistral.quantization == "int8"


def test_load_config_substitutes_env() -> None:
    base = Path(__file__).resolve().parent.parent.parent
    config_path = base / "config" / "anomaly_detection.yaml"
    if not config_path.exists():
        pytest.skip("config/anomaly_detection.yaml 不存在")
    os.environ["NEO4J_PASSWORD"] = "secret123"
    cfg = load_config(str(config_path))
    assert cfg.knowledge_graph.neo4j.password == "secret123"
    os.environ.pop("NEO4J_PASSWORD", None)


def test_load_config_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match="不存在"):
        load_config("/nonexistent/anomaly_detection.yaml")


def test_validation_confidence_threshold() -> None:
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump({
            "detection": {"enabled_types": ["x"], "confidence_threshold": 1.5, "timeout_seconds": 30},
            "models": {"biomistral": {"path": "p", "quantization": "int8"}, "faprompt": {"enabled": True, "model_path": "p"}},
            "rag": {"milvus": {}, "top_k": 3, "min_relevance": 0.5},
            "knowledge_graph": {"neo4j": {"uri": "bolt://x", "user": "u", "password": ""}, "max_depth": 3, "max_nodes": 100, "query_timeout": 5},
            "agent": {"anomaly_skill": {"trigger_keywords": []}, "hallucination_skill": {"trigger_keywords": []}},
            "privacy": {"enable_pii_removal": True, "encrypt_storage": True, "log_sensitive_info": False},
            "performance": {"batch_size": 10, "enable_cache": True, "log_metrics": True},
        }, f, allow_unicode=True)
        path = f.name
    try:
        with pytest.raises(ValueError, match="confidence_threshold"):
            load_config(path)
    finally:
        os.unlink(path)
