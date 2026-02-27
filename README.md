# 细粒度异常检测功能模块（阶段 1 + 阶段 2 无算力版）

本仓库实现医疗报告细粒度异常检测的基础设施、核心数据模型与 RAG 集成。需求、设计与任务清单见本仓库 `docs/`：

- **规格**：[docs/spec.md](docs/spec.md)
- **设计**：[docs/design.md](docs/design.md)
- **任务清单**：[docs/tasks.md](docs/tasks.md)
- **测试数据与路径说明**：[docs/DATA_AND_PATHS.md](docs/DATA_AND_PATHS.md)

## 阶段 1 已实现内容

- **目录结构**：`src/fine_grained_anomaly/`（models、config、privacy、anomaly_types）、`tests/`（unit、property）、`config/`
- **核心数据类**：`Evidence`、`Anomaly`、`AnomalyDetectionResult`、`Hallucination`、`VERITASScore`、`HallucinationDetectionResult`
- **配置**：`config/anomaly_detection.yaml` 模板与 `load_config()`（YAML + 环境变量替换 + Pydantic 校验）
- **异常类型**：三类枚举（SemanticContradiction、LogicalInconsistency、CrossModalConflict）、SNOMED CT/ICD-10 映射、每类至少 3 个示例、`list_anomaly_types()` / `get_anomaly_type_registry()`
- **隐私**：PII 检测与脱敏（`redact_pii`、`detect_pii`）、日志过滤器 `SensitiveDataFilter`、加密存储 `SecureStorage`
- **测试**：单元测试（schemas、config、anomaly_types、privacy）+ 属性测试（结果标准化、异常类型映射与示例、隐私）

## 阶段 2 已实现内容（无算力版）

- **RAG 集成**：`rag/` 子包，`RAGIntegrationService`（复用主项目 VectorStore/DocumentProcessor 注入）、`KnowledgeChunk`、`RetrievalResult`；`retrieve_medical_knowledge`、`retrieve_with_snomed_ct`、`retrieve_with_icd10`；检索不足时警告与 `insufficient_results` 标记
- **BioMistral 占位**：`ml/` 子包，`MedicalNLPProtocol`（实体提取、症状/诊断提取、NLI 矛盾分数）、`MedicalNLPStub`（无模型，返回空/0）
- **语义矛盾检测器**：`SemanticContradictionDetector`（RAG + 协议注入），Stub 下辅以规则示例（胸痛/心肺听诊正常等），证据链来自 RAG
- **逻辑不一致检测器**：`LogicalInconsistencyDetector`（基础版，无知识图谱），Stub + 规则示例（血压正常+高血压等）
- **测试**：RAG 单元/属性测试（Mock VectorStore）、语义矛盾/逻辑不一致检测器单元测试（Mock RAG + Stub）；Milvus 真实连接测试已标记跳过

**说明**：任务 2.3（BioMistral 模型）、2.4 及依赖真实 Milvus 的 2.2.2 在无算力环境下已跳过；有算力后接入 2.3 与阶段三知识图谱即可升级为完整版。

## 环境与运行

- Python 3.10+
- 依赖：`pip install -e ".[dev]"`（见 `pyproject.toml`）

运行测试（不依赖 GPU/Milvus/Neo4j；测试数据与路径见 [docs/DATA_AND_PATHS.md](docs/DATA_AND_PATHS.md)）：

```bash
# 克隆后进入项目根目录
cd fine-grained-anomaly-detection
pip install -e ".[dev]"
python -m pytest tests/ -v
```

## 上传到 GitHub

若将本目录作为独立仓库推送到 [GoingFall/fine-grained-anomaly-detection](https://github.com/GoingFall/fine-grained-anomaly-detection)：

1. 在本地本目录下初始化 Git（若尚未初始化）：  
   `git init`
2. 添加远程：  
   `git remote add origin https://github.com/GoingFall/fine-grained-anomaly-detection.git`
3. 添加并提交所有文件（含 `docs/spec.md`、`docs/design.md`、`docs/tasks.md`、`docs/DATA_AND_PATHS.md`），然后推送：  
   `git add .` → `git commit -m "..."` → `git push -u origin main`（或你的默认分支名）

上传前已包含：规格/设计/任务清单三份文档（见 `docs/`）、测试数据与路径说明（`docs/DATA_AND_PATHS.md`）。无需附带外部测试数据即可通过当前全部测试。

## 后续阶段

- **阶段 2 补齐**：任务 2.3/2.4（BioMistral 真实模型与测试）、2.2.2 真实 Milvus 连接测试
- **阶段 3**：知识图谱（Neo4j）、GraphRAG、Agentic Traversal、增强逻辑不一致检测器
