# 测试数据与路径说明

本文档说明本仓库中与测试、配置及数据相关的路径与数据来源，便于复现与上传到独立仓库（如 GitHub）时环境一致。

## 1. 项目根与相对路径约定

- **项目根**：克隆本仓库后的根目录（即包含 `src/`、`config/`、`tests/`、`docs/` 的目录）。
- 以下路径均相对于**项目根**书写。

## 2. 配置文件路径

| 用途         | 路径                         | 说明 |
|--------------|------------------------------|------|
| 主配置       | `config/anomaly_detection.yaml` | 检测开关、RAG、知识图谱、模型、隐私等；支持环境变量占位符如 `${NEO4J_PASSWORD}`。 |
| 配置加载默认 | 由 `fine_grained_anomaly.config.load_config()` 解析 | 未传 `config_path` 时，默认使用项目根下的 `config/anomaly_detection.yaml`。 |

单元测试中配置路径通过 `Path(__file__).resolve().parent.parent.parent` 定位到项目根，再拼接 `config/anomaly_detection.yaml`。

## 3. 当前测试数据来源（无需外部数据）

当前测试**不依赖任何外部数据文件**，无需下载数据集即可运行全部用例：

- **单元测试**：使用代码内构造的 Mock 数据或内联字符串（如 RAG 的 `VectorStore`/`DocumentProcessor` Mock、检测器用例中的「胸痛，心肺听诊正常」「血压正常，诊断高血压」等）。
- **属性测试**：使用 Hypothesis 生成的随机输入与 Mock 返回值，无外部数据路径。
- **配置测试**：读取项目内 `config/anomaly_detection.yaml`；缺失时部分用例会 `pytest.skip`。

因此，**当前测试不涉及任何测试数据目录或外部数据集路径**。

## 4. 规格与设计中的测试数据（后续可选）

根据 `docs/spec.md` 与 `docs/design.md`，后续若扩展为端到端或集成测试，建议使用以下数据来源（本仓库**未包含**这些数据，需自行获取并脱敏）：

| 用途               | 建议来源        | 说明 |
|--------------------|-----------------|------|
| 仅文本异常检测     | **CBLUE**       | 中文医疗文本；用于语义矛盾、逻辑不一致等仅文本类型测试。 |
| 跨模态冲突端到端   | **IU X-Ray**    | 影像 + 报告；用于跨模态冲突检测与端到端测试。 |
| 半合成异常样本     | 对抗性改写生成  | 由本模块 Semi_Synthetic_Anomaly 生成器（阶段四）生成，用于评估与鲁棒性测试。 |

规格要求：测试样本需经脱敏处理；测试套件建议至少 20 个标注异常样本，每种异常类型至少 5 个。若将上述数据放入仓库，建议放在项目根下统一目录（例如 `data/`），并在本说明中补充实际子路径与使用方式。

## 5. 测试代码中的路径

| 位置                     | 路径/方式 |
|--------------------------|-----------|
| 测试发现与 Python 路径   | `conftest.py` 将 `tests/` 的父目录下的 `src` 加入 `sys.path`，即项目根下的 `src/`。 |
| 配置路径（单元测试）     | `tests/unit/test_config_loader.py` 中通过 `base = Path(__file__).resolve().parent.parent.parent` 得到项目根，再 `base / "config" / "anomaly_detection.yaml"`。 |
| 加密存储默认目录         | `SecureStorage` 默认 `base_dir` 为 `~/.anomaly_detection_store`（用户主目录下）；测试中使用 `tempfile.TemporaryDirectory()`，不依赖固定路径。 |

## 6. 文档路径（本仓库内）

| 文档       | 路径           |
|------------|----------------|
| 需求规格   | `docs/spec.md` |
| 设计文档   | `docs/design.md` |
| 任务清单   | `docs/tasks.md` |
| 本说明     | `docs/DATA_AND_PATHS.md` |

## 7. 上传到 GitHub 时的建议

- 确保 `config/anomaly_detection.yaml` 已提交（不含真实密码；敏感项使用环境变量占位符）。
- 无需提交任何测试数据即可通过当前全部测试。
- 若后续添加 CBLUE/IU X-Ray 等，建议使用 `.gitignore` 排除原始数据，或在文档中说明数据获取与放置路径，避免仓库体积过大。
