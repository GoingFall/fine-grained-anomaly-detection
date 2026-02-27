# fine-grained-anomaly-detection Specification

## Purpose

细粒度异常检测功能模块旨在为医疗报告分析系统提供知识增强的异常检测能力。该模块将识别医疗报告中的语义矛盾、逻辑不一致和跨模态冲突等细粒度异常类型，并结合 RAG（检索增强生成）、知识图谱和大语言模型提供可解释的异常检测结果。

本模块将集成到现有的医疗 AI Agent 架构中，复用项目已有的 RAG 系统、知识图谱（Neo4j）、医疗知识库（SNOMED CT、ICD-10）以及 BioMistral 等医疗语言模型，并参考 FAPrompt 的零样本异常检测技术。

### 依赖与假设

1. **主项目技术栈**：本模块优先使用主项目的 Milvus 向量存储和 Neo4j 知识图谱；若集成 rag_agent，需通过适配层统一接口。
2. **GraphRAG 与 Agentic_Traversal 实现归属**：在架构设计文档中定义。
3. **跨模态异常检测**：依赖 Cross_Modal_Alignment 模块（experiments/cross_modal_alignment/）。
4. **幻觉检测**：方法与类型定义对齐 docs/20251225 研究计划中的 VERITAS 框架与五类幻觉分类。

### 参考资料

- 参考项目与文档、术语表及完整需求表述见原需求文档：`.kiro/specs/fine-grained-anomaly-detection/requirements.md`（迁移后可归档）
- 技术架构与设计见：`design.md`

## Requirements

### Requirement: 异常类型定义与分类

- THE Anomaly_Detection_Module SHALL 定义 Semantic_Contradiction 类型，包括症状与体征矛盾、诊断与检查结果矛盾
- THE Anomaly_Detection_Module SHALL 定义 Logical_Inconsistency 类型，包括诊断逻辑错误、治疗方案与诊断不符
- THE Anomaly_Detection_Module SHALL 定义 Cross_Modal_Conflict 类型，包括影像与文本不一致、实验室数据与临床描述冲突
- THE Anomaly_Detection_Module SHALL 将每个异常类型映射到 Medical_Knowledge_Base 中的相关医疗概念
- THE Anomaly_Detection_Module SHALL 为每个异常类型提供至少 3 个典型示例用于验证
- THE Anomaly_Detection_Module SHALL 支持异常类型列表可配置或可扩展，并提供标准化的异常检测结果格式（包括置信度/异常分数）供 Open_Set_Detection 模块消费

### Requirement: 知识增强异常检测算法

- WHEN 接收到医疗报告文本输入时，THE Anomaly_Detection_Module SHALL 使用 RAG_System 检索相关医疗知识
- WHEN 检索到相关知识后，THE Anomaly_Detection_Module SHALL 使用 BioMistral 模型分析报告与知识的一致性
- THE Anomaly_Detection_Module SHALL 查询 Knowledge_Graph 获取医疗概念之间的关系约束
- WHEN 发现潜在异常时，THE Anomaly_Detection_Module SHALL 生成 Evidence_Chain 记录检测推理过程
- THE Anomaly_Detection_Module SHALL 为每个检测结果计算 Confidence_Score，范围为 0.0 到 1.0
- WHERE FAPrompt 方法可用时，THE Anomaly_Detection_Module SHALL 支持零样本异常检测模式

### Requirement: RAG 系统集成

- THE Anomaly_Detection_Module SHALL 使用项目现有的 Vector_Store（Milvus）进行知识检索
- WHEN 执行异常检测时，THE Anomaly_Detection_Module SHALL 检索至少 3 个相关医疗知识片段
- THE Anomaly_Detection_Module SHALL 使用 SNOMED CT 术语标准化检索查询
- THE Anomaly_Detection_Module SHALL 使用 ICD-10 编码关联疾病诊断知识
- WHEN 检索结果不足时，THE Anomaly_Detection_Module SHALL 记录警告日志并降低 Confidence_Score

### Requirement: 知识图谱集成

- THE Anomaly_Detection_Module SHALL 连接到项目现有的 Neo4j 知识图谱
- WHEN 检测 Logical_Inconsistency 时，THE Anomaly_Detection_Module SHALL 查询症状-疾病-治疗的关系路径
- THE Anomaly_Detection_Module SHALL 使用图谱关系验证诊断逻辑的合理性
- THE Anomaly_Detection_Module SHALL 支持 GraphRAG 方法，结合向量检索与图遍历进行联合检索
- THE Anomaly_Detection_Module SHALL 实现节点综合评分机制，综合考虑向量相关性、信息熵、中心性和 PageRank 等多维度指标
- THE Anomaly_Detection_Module SHALL 支持子图提取与上下文构建，为异常检测提供结构化知识背景
- THE Anomaly_Detection_Module SHALL 支持 Agentic_Traversal 方法，实现查询计划、多轮迭代与结果汇总
- THE Anomaly_Detection_Module SHALL 限制单次图谱查询返回节点数不超过 100 个
- WHEN 图谱查询超时（超过 5 秒）时，THE Anomaly_Detection_Module SHALL 终止查询并返回部分结果

### Requirement: Agent 技能系统集成

- THE Anomaly_Detection_Module SHALL 实现 Anomaly_Skill 作为 LangChain_Agent 的可绑定技能
- THE Anomaly_Skill SHALL 支持可配置触发关键词，默认为"异常"、"矛盾"、"不一致"、"冲突"
- WHEN Anomaly_Skill 被触发时，THE LangChain_Agent SHALL 调用 Detection_API 执行异常检测
- THE Anomaly_Skill SHALL 返回结构化结果，包括异常类型、位置、Evidence_Chain 和 Confidence_Score
- THE Anomaly_Skill SHALL 在 Agent 响应中展示异常溯源信息和知识来源引用

### Requirement: 异常检测 API 接口

- THE Detection_API SHALL 提供 POST /api/anomaly/detect 端点接收医疗报告文本
- THE Detection_API SHALL 提供 GET /api/anomaly/types 端点返回支持的异常类型列表
- THE Detection_API SHALL 提供 POST /api/anomaly/explain 端点生成异常检测结果的详细解释
- WHEN API 请求成功时，THE Detection_API SHALL 返回 HTTP 200 状态码和 JSON 格式结果
- WHEN API 请求失败时，THE Detection_API SHALL 返回适当的 HTTP 错误码（400/500）和错误描述
- THE Detection_API SHALL 目标响应时间为 2 秒（仅文本检测），跨模态检测可放宽至 5 秒

### Requirement: 半合成异常样本生成

- THE Anomaly_Detection_Module SHALL 实现基于对抗性改写的 Semi_Synthetic_Anomaly 生成器
- THE Semi_Synthetic_Anomaly 生成器 SHALL 支持 FAT、BERT-Attack、TextFooler 和 Hybrid 四种生成方法
- WHEN 生成 Semantic_Contradiction 样本时，THE 生成器 SHALL 保持语法正确性但引入医学概念矛盾
- WHEN 生成 Logical_Inconsistency 样本时，THE 生成器 SHALL 修改诊断结论使其与症状不符
- THE 生成器 SHALL 为每个生成样本标注异常类型和修改位置
- THE 生成器 SHALL 使用 Medical_Knowledge_Base 验证生成样本符合 Medical_Reasonability 定义

### Requirement: 证据链与可解释性

- WHEN 检测到异常时，THE Anomaly_Detection_Module SHALL 生成 Evidence_Chain 包含推理步骤
- THE Evidence_Chain SHALL 记录使用的知识来源（RAG 检索结果、知识图谱路径）
- THE Evidence_Chain SHALL 记录每个推理步骤的中间结论和置信度
- THE Anomaly_Detection_Module SHALL 生成自然语言解释描述异常原因
- THE 解释文本 SHALL 引用具体的医疗知识条目（SNOMED CT 代码或 ICD-10 编码）
- THE Anomaly_Detection_Module SHALL 在解释中标注 Confidence_Score 并说明不确定性来源

### Requirement: 跨模态异常检测

- WHEN 同时提供医学影像和文本报告时，THE Anomaly_Detection_Module SHALL 检测 Cross_Modal_Conflict
- THE Anomaly_Detection_Module SHALL 依赖 Cross_Modal_Alignment 模块提供的 get_consistency_score 接口计算影像-文本对齐分数
- WHERE FAPrompt 方法可用时，THE Anomaly_Detection_Module SHALL 使用 CAP 方法进行零样本跨模态检测
- WHEN get_consistency_score 分数低于阈值 0.6 时，THE Anomaly_Detection_Module SHALL 标记为潜在 Cross_Modal_Conflict
- THE Anomaly_Detection_Module SHALL 识别影像中的关键医学发现并与报告描述进行对比

### Requirement: 性能与可扩展性

- THE Anomaly_Detection_Module SHALL 在 8GB GPU 内存限制下完成单个报告的仅文本异常检测；跨模态或 FAPrompt 建议 12GB 及以上或量化/按需加载
- THE Anomaly_Detection_Module SHALL 支持批量检测模式，单批次处理 10 个报告
- WHEN 检测任务超过 30 秒时，THE Anomaly_Detection_Module SHALL 终止任务并返回超时错误
- THE Anomaly_Detection_Module SHALL 提供配置选项支持模型量化（INT8/FP16）以降低内存占用
- THE Anomaly_Detection_Module SHALL 设计模块化架构，支持迁移到分布式计算环境
- THE Anomaly_Detection_Module SHALL 记录性能指标（检测时间、内存使用、GPU 利用率）到日志文件

### Requirement: 数据隐私与安全

- THE Anomaly_Detection_Module SHALL 在处理医疗报告前移除或脱敏患者个人身份信息（姓名、身份证号、地址）
- THE Anomaly_Detection_Module SHALL 不将原始医疗报告内容发送到外部 API 或云服务
- THE Anomaly_Detection_Module SHALL 使用本地部署的 BioMistral 模型进行异常检测
- THE Anomaly_Detection_Module SHALL 加密存储异常检测历史记录
- WHEN 记录日志时，THE Anomaly_Detection_Module SHALL 不包含患者敏感信息

### Requirement: 测试与验证

- THE Anomaly_Detection_Module SHALL 提供单元测试覆盖所有异常类型检测逻辑
- THE Anomaly_Detection_Module SHALL 提供集成测试验证 RAG 和知识图谱集成
- THE Anomaly_Detection_Module SHALL 提供端到端测试使用真实医疗报告样本
- THE 测试套件 SHALL 包含至少 20 个标注的异常样本，每种异常类型至少 5 个
- THE 测试样本 SHALL 来自 CBLUE 或 IU X-Ray 数据集，并经过脱敏处理
- THE 测试套件 SHALL 验证 Semi_Synthetic_Anomaly 生成器的输出质量
- THE 测试套件 SHALL 使用属性测试验证往返属性：对于正常报告，检测后应返回无异常结果

### Requirement: 幻觉检测集成

- THE Anomaly_Detection_Module SHALL 支持五种 Hallucination_Type 的检测：内在幻觉、外在幻觉、引用性幻觉、逻辑型幻觉和行为型幻觉
- WHEN 检测内在幻觉时，THE Anomaly_Detection_Module SHALL 识别生成内容中的自相矛盾
- WHEN 检测外在幻觉时，THE Anomaly_Detection_Module SHALL 验证生成内容与 Medical_Knowledge_Base 的一致性
- WHEN 检测引用性幻觉时，THE Anomaly_Detection_Module SHALL 验证引用来源的真实性和准确性
- WHEN 检测逻辑型幻觉时，THE Anomaly_Detection_Module SHALL 验证推理过程是否违反逻辑规则
- WHEN 检测行为型幻觉时，THE Anomaly_Detection_Module SHALL 验证模型输出是否符合预期行为规范
- THE Anomaly_Detection_Module SHALL 实现 VERITAS 三维忠实度评估，包括事实准确性、上下文一致性和可验证性
- THE Detection_API SHALL 提供 POST /api/anomaly/hallucination 端点接收幻觉检测请求
- THE Hallucination_Detection_Skill SHALL 作为 LangChain_Agent 的可绑定技能，支持触发关键词"幻觉"、"虚构"、"不真实"
- WHEN 幻觉检测完成时，THE Anomaly_Detection_Module SHALL 返回结构化结果，包括幻觉类型、位置、VERITAS 评分和 Evidence_Chain
- THE Anomaly_Detection_Module SHALL 在异常检测结果中增加幻觉检测维度，与三类异常并列展示
