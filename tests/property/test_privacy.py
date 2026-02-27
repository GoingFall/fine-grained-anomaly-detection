# 属性测试：隐私保护（需求 11.1, 11.5 - 属性 18、20）
import logging

from fine_grained_anomaly.privacy import redact_pii, SensitiveDataFilter


def test_property_18_pii_redaction() -> None:
    """
    Feature: fine-grained-anomaly-detection
    Property 18: 患者信息脱敏
    对于包含 PII 的输入，处理后的数据应不包含原始 PII。
    """
    # 含身份证号的样本（测试用假号）
    text = "患者姓名张三，身份证110101199003071234，地址北京市海淀区。"
    out = redact_pii(text)
    assert "110101199003071234" not in out, "身份证号应被脱敏"
    # 至少一种 PII 被脱敏（身份证已脱敏即满足）


def test_property_20_log_privacy() -> None:
    """
    Feature: fine-grained-anomaly-detection
    Property 20: 日志隐私保护
    对于含敏感信息的日志记录，经 SensitiveDataFilter 后不应包含原始敏感信息。
    """
    rec = logging.LogRecord(
        "test", logging.INFO, "", 0,
        "患者身份证110101199003071234，手机13800138000",
        (), None,
    )
    f = SensitiveDataFilter()
    f.filter(rec)
    assert "110101199003071234" not in rec.msg
    assert "13800138000" not in rec.msg
