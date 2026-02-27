# 单元测试：异常类型与映射
from fine_grained_anomaly.anomaly_types import (
    AnomalyTypeEnum,
    get_anomaly_type_registry,
    list_anomaly_types,
)
from fine_grained_anomaly.anomaly_types.registry import (
    ANOMALY_TYPE_IDS,
    ANOMALY_TYPE_EXAMPLES,
    ANOMALY_TYPE_MEDICAL_MAPPING,
)


def test_registry_has_three_types() -> None:
    reg = get_anomaly_type_registry()
    assert len(reg) == 3
    assert set(reg.keys()) == set(ANOMALY_TYPE_IDS)


def test_each_type_has_examples_and_mapping() -> None:
    for type_id in ANOMALY_TYPE_IDS:
        assert len(ANOMALY_TYPE_EXAMPLES[type_id]) >= 3
        assert len(ANOMALY_TYPE_MEDICAL_MAPPING[type_id]) >= 1


def test_list_anomaly_types() -> None:
    lst = list_anomaly_types()
    assert len(lst) == 3
    for item in lst:
        assert "id" in item and "name" in item and "description" in item and "examples" in item


def test_enum_id_roundtrip() -> None:
    from fine_grained_anomaly.anomaly_types.registry import id_to_enum, enum_to_id
    for e in AnomalyTypeEnum:
        assert id_to_enum(enum_to_id(e)) == e
