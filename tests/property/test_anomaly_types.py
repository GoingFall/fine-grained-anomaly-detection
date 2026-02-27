# 属性测试：异常类型映射与示例（需求 1.4, 1.5 - 属性 1、2）
from fine_grained_anomaly.anomaly_types.registry import (
    ANOMALY_TYPE_IDS,
    ANOMALY_TYPE_MEDICAL_MAPPING,
    ANOMALY_TYPE_EXAMPLES,
    get_anomaly_type_registry,
)


def test_property_1_anomaly_type_mapping() -> None:
    """
    Feature: fine-grained-anomaly-detection
    Property 1: 异常类型映射完整性
    对于任意异常类型，应能映射到至少一个医疗概念（SNOMED CT 或 ICD-10）。
    """
    for type_id in ANOMALY_TYPE_IDS:
        mapping = ANOMALY_TYPE_MEDICAL_MAPPING[type_id]
        assert len(mapping) >= 1, f"类型 {type_id} 无医疗概念映射"
        for m in mapping:
            assert m.get("system") in ("SNOMED CT", "ICD-10")
            assert "code" in m and "display" in m


def test_property_2_anomaly_type_examples() -> None:
    """
    Feature: fine-grained-anomaly-detection
    Property 2: 异常类型示例充分性
    对于任意异常类型，应提供至少 3 个典型示例。
    """
    for type_id in ANOMALY_TYPE_IDS:
        examples = ANOMALY_TYPE_EXAMPLES[type_id]
        assert len(examples) >= 3, f"类型 {type_id} 示例不足 3 个"


def test_registry_contains_mapping_and_examples() -> None:
    """通过 get_anomaly_type_registry 返回的结构包含 mapping 与 examples。"""
    reg = get_anomaly_type_registry()
    for type_id, info in reg.items():
        assert "medical_mapping" in info and len(info["medical_mapping"]) >= 1
        assert "examples" in info and len(info["examples"]) >= 3
