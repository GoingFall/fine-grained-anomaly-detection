# 单元测试：隐私模块（PII、日志过滤、加密存储）
import logging
import os
import tempfile

import pytest

from fine_grained_anomaly.privacy import redact_pii, detect_pii, SensitiveDataFilter, SecureStorage


def test_redact_id_number() -> None:
    # 18 位身份证示例（测试用假号）
    text = "身份证号110101199003071234请核对。"
    out = redact_pii(text)
    assert "110101199003071234" not in out
    assert "********" in out or "***" in out


def test_redact_name_simple() -> None:
    text = "患者张三，男。"
    out = redact_pii(text)
    assert "张三" not in out


def test_detect_pii_returns_spans() -> None:
    text = "患者李四就诊。"
    spans = detect_pii(text)
    # 可能检测到“李四”为姓名
    assert isinstance(spans, list)


def test_log_filter_redacts_message() -> None:
    # 直接对 LogRecord 应用 filter，检查 msg 被脱敏
    rec = logging.LogRecord("n", logging.INFO, "", 0, "用户身份证110101199003071234", (), None)
    f = SensitiveDataFilter()
    f.filter(rec)
    assert "110101199003071234" not in rec.msg


def test_secure_storage_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as d:
        s = SecureStorage(key="test-key-32-bytes-long!!!!!", base_dir=d)
        s.write_encrypted("subdir/record.bin", b"hello world")
        out = s.read_encrypted("subdir/record.bin")
        assert out == b"hello world"


def test_secure_storage_missing_file() -> None:
    with tempfile.TemporaryDirectory() as d:
        s = SecureStorage(key="test-key", base_dir=d)
        with pytest.raises(FileNotFoundError):
            s.read_encrypted("nonexistent.bin")
