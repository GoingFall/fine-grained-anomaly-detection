# 设计文档：细粒度异常检测功能模块

## 概述

细粒度异常检测功能模块是一个知识增强的医疗报告异常检测系统，旨在识别医疗报告中的语义矛盾、逻辑不一致和跨模态冲突等细粒度异常类型。该模块集成 RAG（检索增强生成）、知识图谱和大语言模型，提供可解释的异常检测结果。

### 核心能力

- 三类细粒度异常检测：语义矛盾、逻辑不一致、跨模态冲突
- 五类幻觉检测：内在幻觉、外在幻觉、引用性幻觉、逻辑型幻觉、行为型幻觉
- 知识增强检测：结合 RAG、知识图谱（Neo4j）和医疗知识库（SNOMED CT、ICD-10）
- 零样本异常检测：基于 FAPrompt 的 CAP/DAP 方法
- 半合成异常样本生成：支持 FAT、BERT-Attack、TextFooler、Hybrid 四种方法
- Agent 技能系统集成：作为 LangChain Agent 的可绑定技能
- 完整证据链：提供可追溯的检测依据和知识来源

### 技术栈

- 向量存储：Milvus（主项目已有）
- 知识图谱：Neo4j（主项目已有）
- 医疗知识库：SNOMED CT、ICD-10（主项目已有）
- 医疗语言模型：BioMistral（主项目已有）
- 零样本异常检测：FAPrompt（参考实现：reference_repos/FAPrompt/）
- 跨模态对齐：Cross_Modal_Alignment 模块（experiments/cross_modal_alignment/）
- 对抗性改写：adversarial-fraud-detection（adversarial_rewrite/adversarial-fraud-detection/exp3/）
- Agent 框架：LangChain（参考：rag_agent/RAG-legal-provision/）

**参考文档**：
- GraphRAG/Agentic Traversal 设计：docs/20251225/DEVELOPER_GUIDE.md
- VERITAS 与幻觉检测方法论：docs/20251225/研究计划.md
- 多模态医疗分析接口层可参考：docs/medical_ai_agent_docs 的 implementation_guide（阶段 3.1 MultimodalMedicalAnalyzer）

## 架构设计

### 系统架构图


```mermaid
graph TB
    subgraph "API 层"
        A[FastAPI 端点] --> B[/api/anomaly/detect]
        A --> C[/api/anomaly/types]
        A --> D[/api/anomaly/explain]
        A --> E[/api/anomaly/hallucination]
    end
    
    subgraph "服务编排层"
        F[AnomalyDetectionService] --> G[检测引擎]
        F --> H[证据链生成器]
        F --> I[结果格式化器]
    end
    
    subgraph "核心检测层"
        G --> J[语义矛盾检测器]
        G --> K[逻辑不一致检测器]
        G --> L[跨模态冲突检测器]
        G --> M[幻觉检测器]
    end
    
    subgraph "知识增强层"
        N[RAG 服务] --> O[Milvus 向量检索]
        P[知识图谱服务] --> Q[Neo4j 图遍历]
        R[医疗知识库] --> S[SNOMED CT]
        R --> T[ICD-10]
    end
    
    subgraph "模型层"
        U[BioMistral] --> V[医疗文本理解]
        W[FAPrompt] --> X[零样本异常检测]
        Y[Cross_Modal_Alignment] --> Z[跨模态一致性评分]
    end
    
    subgraph "Agent 集成层"
        AA[LangChain Agent] --> AB[Anomaly_Skill]
        AA --> AC[Hallucination_Detection_Skill]
    end
    
    B --> F
    D --> F
    E --> F
    
    J --> N
    J --> P
    J --> U
    
    K --> N
    K --> P
    K --> U
    
    L --> Y
    L --> W
    
    M --> N
    M --> P
    M --> U
    
    AB --> F
    AC --> F
    
    N --> O
    P --> Q
    
    style A fill:#e1f5ff
    style F fill:#fff4e1
    style G fill:#ffe1e1
    style N fill:#e1ffe1
    style U fill:#f0e1ff
    style AA fill:#ffe1f0
```

### 模块化架构设计


本模块采用分层模块化架构，支持 8GB GPU（仅文本检测）和 12GB+ GPU（跨模态检测）两种部署模式：

**核心原则**：
- 模块化设计：各检测器独立实现，可单独测试和优化
- 按需加载：根据检测类型动态加载模型，节省内存
- 接口标准化：统一的输入输出格式，便于集成和扩展
- 可配置性：支持异常类型、阈值、触发关键词等配置

**GraphRAG/Agentic_Traversal 实现归属决策**：

经过分析，本模块采用**选项 A：基于 Milvus+Neo4j 自实现**，理由如下：

1. **技术栈一致性**：主项目已有 Milvus 和 Neo4j，无需引入新依赖
2. **性能优化**：针对医疗异常检测场景优化图遍历策略，避免通用框架的性能开销
3. **简化部署**：减少外部服务依赖，降低部署复杂度
4. **可控性**：完全掌控实现细节，便于针对医疗场景优化

实现方式：
- 参考 DEVELOPER_GUIDE.md 中的 GraphRAG 流程（向量检索 + 图遍历 + 节点综合评分）
- 参考 Agentic_Traversal 的查询计划、多轮迭代机制
- 复用主项目的 src/rag/ 和 Neo4j 连接
- 在本模块内实现医疗专用的图遍历策略（如症状→体征→诊断路径）

### 部署模式

**模式 1：仅文本检测（8GB GPU）**
- 加载：BioMistral（量化为 INT8/FP16）
- 检测：语义矛盾、逻辑不一致、幻觉检测
- 内存占用：约 6-7GB

**模式 2：跨模态检测（12GB+ GPU）**
- 加载：BioMistral + Cross_Modal_Alignment + FAPrompt
- 检测：全部异常类型
- 内存占用：约 10-12GB
- 优化：模型量化、按需加载、批量处理

## 组件和接口

### 核心组件

#### 1. 异常检测引擎（AnomalyDetectionEngine）


**职责**：协调各类异常检测器，管理检测流程

**接口**：
```python
class AnomalyDetectionEngine:
    def detect(
        self,
        text: str,
        image: Optional[np.ndarray] = None,
        anomaly_types: Optional[List[str]] = None
    ) -> AnomalyDetectionResult:
        """
        执行异常检测
        
        Args:
            text: 医疗报告文本
            image: 可选的医学影像
            anomaly_types: 要检测的异常类型列表，None 表示检测所有类型
            
        Returns:
            AnomalyDetectionResult: 检测结果，包含异常列表、证据链、置信度
        """
        pass
    
    def detect_hallucination(
        self,
        text: str,
        context: Optional[str] = None
    ) -> HallucinationDetectionResult:
        """
        执行幻觉检测
        
        Args:
            text: 待检测文本
            context: 可选的上下文信息
            
        Returns:
            HallucinationDetectionResult: 幻觉检测结果
        """
        pass
```

**实现要点**：
- 根据输入类型（仅文本 vs 文本+影像）选择检测器
- 并行执行多个检测器以提高效率
- 聚合检测结果并生成统一的证据链
- 超时控制：单个检测任务 30 秒超时

#### 2. 语义矛盾检测器（SemanticContradictionDetector）

**职责**：检测报告中的语义矛盾（如"胸痛"与"心肺听诊正常"）

**检测流程**：
1. 使用 BioMistral 提取医学实体和关系
2. 通过 RAG 检索相关医疗知识（症状-体征关联）
3. 使用 NLI 模型判断句子间的蕴含/矛盾关系
4. 查询知识图谱验证医学概念间的兼容性
5. 生成矛盾位置、类型和证据链

**接口**：
```python
class SemanticContradictionDetector:
    def detect(self, text: str) -> List[Anomaly]:
        """检测语义矛盾"""
        pass
```

#### 3. 逻辑不一致检测器（LogicalInconsistencyDetector）

**职责**：检测诊断结论与症状体征的逻辑不一致

**检测流程**：
1. 提取症状、体征、诊断结论
2. 通过知识图谱查询症状→疾病→治疗的标准路径
3. 使用 GraphRAG 获取相关诊断规则
4. 比对实际诊断与标准路径的偏差
5. 计算逻辑一致性分数

**接口**：
```python
class LogicalInconsistencyDetector:
    def detect(self, text: str) -> List[Anomaly]:
        """检测逻辑不一致"""
        pass
```

#### 4. 跨模态冲突检测器（CrossModalConflictDetector）


**职责**：检测医学影像与文本报告的不一致

**检测流程**：
1. 调用 Cross_Modal_Alignment 的 get_consistency_score 接口
2. 如果一致性分数 < 0.6，标记为潜在冲突
3. 当分数低于阈值或需要细粒度判断时，使用 FAPrompt 的 CAP 方法补充检测
4. 提取影像关键发现并与报告描述对比
5. 生成冲突位置和证据

**接口**：
```python
class CrossModalConflictDetector:
    def detect(self, text: str, image: np.ndarray) -> List[Anomaly]:
        """检测跨模态冲突"""
        pass
    
    def _get_consistency_score(self, text: str, image: np.ndarray) -> float:
        """调用 Cross_Modal_Alignment 模块获取一致性分数"""
        pass
```

**与 Cross_Modal_Alignment 的接口契约**：
```python
# Cross_Modal_Alignment 模块提供的接口
def get_consistency_score(
    image: np.ndarray,
    text: str,
    method: str = "mir"  # "mir", "moca", "revtaf"
) -> float:
    """
    计算影像-文本一致性分数
    
    Args:
        image: 医学影像数组
        text: 报告文本
        method: 对齐方法
        
    Returns:
        float: 一致性分数 [0, 1]，越高越一致
    """
    pass
```

#### 5. 幻觉检测器（HallucinationDetector）

**职责**：检测五类幻觉（内在、外在、引用性、逻辑型、行为型）

**检测流程**：
1. **内在幻觉**：使用 NLI 检测文本内部矛盾
2. **外在幻觉**：通过 RAG 检索验证断言与知识库的一致性
3. **引用性幻觉**：验证引用标签与被引用内容的匹配度
4. **逻辑型幻觉**：检查推理过程的逻辑有效性
5. **行为型幻觉**：评估模型输出是否符合预期行为规范

**VERITAS 三维忠实度评估**：
- 事实准确性（Factual Accuracy）：与知识库的一致性
- 上下文一致性（Contextual Consistency）：与上下文的一致性
- 可验证性（Verifiability）：是否可通过证据验证

*与 docs/20251225 研究计划中的 VERITAS 框架对应：事实准确性对应与知识库/证据的一致性，上下文一致性对应信息-思索/思索-答案一致性，可验证性对应引用与证据可追溯性。*

**接口**：
```python
class HallucinationDetector:
    def detect(
        self,
        text: str,
        context: Optional[str] = None
    ) -> HallucinationDetectionResult:
        """检测幻觉"""
        pass
    
    def evaluate_veritas(self, text: str, context: str) -> VERITASScore:
        """VERITAS 三维评估"""
        pass
```

#### 6. RAG 集成服务（RAGIntegrationService）


**职责**：封装 RAG 检索逻辑，提供医疗知识检索能力

**接口**：
```python
class RAGIntegrationService:
    def __init__(self, vector_store: VectorStore):
        """
        初始化 RAG 服务
        
        Args:
            vector_store: Milvus 向量存储实例（复用主项目）
        """
        self.vector_store = vector_store
        self.embedding_model = self._load_embedding_model()
    
    def retrieve_medical_knowledge(
        self,
        query: str,
        top_k: int = 3,
        knowledge_types: Optional[List[str]] = None
    ) -> List[KnowledgeChunk]:
        """
        检索医疗知识
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            knowledge_types: 知识类型过滤（如 ["symptom", "diagnosis"]）
            
        Returns:
            List[KnowledgeChunk]: 检索到的知识片段
        """
        pass
    
    def retrieve_with_snomed_ct(self, concept: str) -> List[str]:
        """使用 SNOMED CT 标准化查询"""
        pass
    
    def retrieve_with_icd10(self, diagnosis: str) -> List[str]:
        """使用 ICD-10 编码关联诊断知识"""
        pass
```

**实现要点**：
- 复用主项目的 src/rag/vector_store.py
- 集成 SNOMED CT 和 ICD-10 术语标准化
- 当检索结果不足时记录警告并降低置信度

#### 7. 知识图谱服务（KnowledgeGraphService）

**职责**：提供知识图谱查询和推理能力

**接口**：
```python
class KnowledgeGraphService:
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        """初始化 Neo4j 连接"""
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    
    def query_symptom_disease_path(
        self,
        symptoms: List[str],
        max_depth: int = 3
    ) -> List[Path]:
        """查询症状→疾病→治疗的关系路径"""
        pass
    
    def verify_diagnosis_logic(
        self,
        symptoms: List[str],
        diagnosis: str
    ) -> LogicVerificationResult:
        """验证诊断逻辑的合理性"""
        pass
    
    def graph_rag_retrieval(
        self,
        query: str,
        initial_nodes: List[str],
        max_depth: int = 2,
        top_k: int = 10
    ) -> GraphRAGResult:
        """
        GraphRAG 检索：向量检索 + 图遍历 + 节点评分
        
        参考 DEVELOPER_GUIDE.md 的实现：
        1. 向量检索获取初始节点
        2. BFS 图遍历获取子图
        3. 节点综合评分（相关性、熵、中心性、PageRank）
        4. 返回 Top-K 节点
        """
        pass
    
    def agentic_traversal(
        self,
        query: str,
        max_iterations: int = 3
    ) -> AgenticTraversalResult:
        """
        Agentic Traversal：查询计划 + 多轮迭代
        
        参考 DEVELOPER_GUIDE.md 的实现：
        1. 理解图谱模式
        2. 生成查询计划
        3. 执行图查询
        4. 评估结果并决定是否继续
        5. 汇总信息
        """
        pass
```

**实现要点**：
- 复用主项目的 Neo4j 连接
- 实现医疗专用的图遍历策略（症状→体征→诊断路径）
- 医疗概念与异常类型建模可参考 rag_agent/RAG-legal-provision/ 中的 Topic/Concept/TEACHES/PRACTICES 等细粒度关系，用于症状-体征-诊断的图谱 schema 或关系设计
- 限制单次查询返回节点数 ≤ 100
- 查询超时控制：5 秒超时


#### 8. 半合成异常样本生成器（SemiSyntheticAnomalyGenerator）

**职责**：生成半合成异常样本用于训练、评估与鲁棒性评估

**接口**：
```python
class SemiSyntheticAnomalyGenerator:
    def generate(
        self,
        original_text: str,
        anomaly_type: str,
        method: str = "hybrid"  # "fat", "bert_attack", "textfooler", "hybrid"
    ) -> SyntheticAnomaly:
        """
        生成半合成异常样本
        
        Args:
            original_text: 原始正常报告
            anomaly_type: 异常类型（semantic_contradiction, logical_inconsistency）
            method: 生成方法
            
        Returns:
            SyntheticAnomaly: 包含异常文本、异常类型、修改位置
        """
        pass
    
    def verify_medical_reasonability(self, text: str) -> bool:
        """验证生成样本的医学合理性"""
        pass
```

**实现要点**：
- 参考 adversarial_rewrite/adversarial-fraud-detection/exp3/ 的四种方法实现
- FAT：嵌入空间扰动
- BERT-Attack：掩码语言模型
- TextFooler：同义词替换
- Hybrid：混合方法
- 使用 SNOMED CT/ICD-10 验证医学合理性
- 半合成异常样本除用于训练与评估集构建外，还用于异常检测模型的鲁棒性评估（用对抗样本测试模型对未知异常模式的泛化能力）；对抗样本比例（如 10%/25%/50%）由调用方或训练流水线配置，本生成器仅负责单样本生成

#### 9. Agent 技能系统（AgentSkillSystem）

**职责**：将异常检测功能集成为 LangChain Agent 技能

**接口**：
```python
class AnomalySkill(BaseTool):
    """异常检测技能"""
    name = "anomaly_detection"
    description = "检测医疗报告中的异常（语义矛盾、逻辑不一致、跨模态冲突）"
    trigger_keywords = ["异常", "矛盾", "不一致", "冲突"]
    
    def _run(self, text: str, image: Optional[str] = None) -> str:
        """执行异常检测"""
        pass

class HallucinationDetectionSkill(BaseTool):
    """幻觉检测技能"""
    name = "hallucination_detection"
    description = "检测生成内容中的幻觉现象"
    trigger_keywords = ["幻觉", "虚构", "不真实"]
    
    def _run(self, text: str, context: Optional[str] = None) -> str:
        """执行幻觉检测"""
        pass
```

**实现要点**：
- 参考 rag_agent/RAG-legal-provision/ 的 Skill 设计
- 支持可配置触发关键词
- 返回结构化结果，包含异常类型、位置、证据链、置信度
- 在 Agent 响应中展示异常溯源信息

### API 接口定义

#### POST /api/anomaly/detect

**请求**：
```json
{
  "text": "患者主诉胸痛，心肺听诊正常，诊断为心肌梗死",
  "image": "base64_encoded_image_data",  // 可选
  "anomaly_types": ["semantic_contradiction", "logical_inconsistency"],  // 可选
  "options": {
    "include_evidence": true,
    "confidence_threshold": 0.6
  }
}
```

**响应**：
```json
{
  "anomalies": [
    {
      "type": "semantic_contradiction",
      "location": {"start": 0, "end": 20},
      "description": "症状'胸痛'与体征'心肺听诊正常'存在矛盾",
      "confidence": 0.85,
      "evidence_chain": [
        {
          "source": "SNOMED CT",
          "content": "胸痛通常伴随心肺异常体征",
          "relevance": 0.9
        }
      ]
    }
  ],
  "overall_confidence": 0.85,
  "processing_time_ms": 1500
}
```


#### GET /api/anomaly/types

**响应**：
```json
{
  "anomaly_types": [
    {
      "id": "semantic_contradiction",
      "name": "语义矛盾",
      "description": "报告中存在相互矛盾的医学陈述",
      "examples": ["胸痛与心肺听诊正常", "发热与体温正常"]
    },
    {
      "id": "logical_inconsistency",
      "name": "逻辑不一致",
      "description": "诊断结论与症状体征不符",
      "examples": ["血压正常但诊断为高血压"]
    },
    {
      "id": "cross_modal_conflict",
      "name": "跨模态冲突",
      "description": "医学影像与文本报告不一致",
      "examples": ["影像显示肺部阴影但报告描述为正常"]
    }
  ]
}
```

#### POST /api/anomaly/explain

**请求**：
```json
{
  "anomaly_id": "anomaly_12345",
  "detail_level": "high"  // "low", "medium", "high"
}
```

**响应**：
```json
{
  "explanation": "检测到语义矛盾：患者主诉'胸痛'通常提示心血管或呼吸系统异常，但体格检查'心肺听诊正常'与此矛盾。根据 SNOMED CT 知识库，胸痛（SCTID: 29857009）常见原因包括心肌缺血、肺栓塞等，这些情况下心肺听诊通常会有异常发现。",
  "evidence_sources": [
    {
      "type": "knowledge_base",
      "name": "SNOMED CT",
      "concept_id": "29857009",
      "concept_name": "Chest pain"
    }
  ],
  "reasoning_steps": [
    "1. 提取症状：胸痛",
    "2. 提取体征：心肺听诊正常",
    "3. 查询知识图谱：胸痛 → 心血管异常 → 听诊异常",
    "4. 检测矛盾：实际体征与预期不符"
  ]
}
```

#### POST /api/anomaly/hallucination

**请求**：
```json
{
  "text": "根据检查结果，患者确诊为罕见的X综合征",
  "context": "检查报告：血常规正常，影像学检查未见异常",
  "hallucination_types": ["extrinsic", "citational"]  // 可选
}
```

**响应**：
```json
{
  "hallucinations": [
    {
      "type": "extrinsic",
      "location": {"start": 10, "end": 25},
      "description": "断言'确诊为X综合征'无法从检查结果中得到证实",
      "confidence": 0.92
    }
  ],
  "veritas_score": {
    "factual_accuracy": 0.3,
    "contextual_consistency": 0.4,
    "verifiability": 0.2,
    "overall": 0.3
  }
}
```

## 数据模型

### 核心数据结构

```python
@dataclass
class Anomaly:
    """异常检测结果"""
    type: str  # semantic_contradiction, logical_inconsistency, cross_modal_conflict
    location: Dict[str, int]  # {"start": 0, "end": 20}
    description: str
    confidence: float  # [0, 1]
    evidence_chain: List[Evidence]
    metadata: Dict[str, Any]

@dataclass
class Evidence:
    """证据"""
    source: str  # "SNOMED CT", "ICD-10", "Knowledge Graph", "RAG"
    content: str
    relevance: float  # [0, 1]
    metadata: Dict[str, Any]

@dataclass
class AnomalyDetectionResult:
    """异常检测结果"""
    anomalies: List[Anomaly]
    overall_confidence: float
    processing_time_ms: int
    metadata: Dict[str, Any]

@dataclass
class HallucinationDetectionResult:
    """幻觉检测结果"""
    hallucinations: List[Hallucination]
    veritas_score: VERITASScore
    processing_time_ms: int

@dataclass
class Hallucination:
    """幻觉"""
    type: str  # intrinsic, extrinsic, citational, logical, behavioral
    location: Dict[str, int]
    description: str
    confidence: float

@dataclass
class VERITASScore:
    """VERITAS 三维忠实度评分"""
    factual_accuracy: float  # [0, 1]
    contextual_consistency: float  # [0, 1]
    verifiability: float  # [0, 1]
    overall: float  # [0, 1]
```


### 数据流图

```mermaid
sequenceDiagram
    participant User
    participant API
    participant Engine
    participant Detector
    participant RAG
    participant KG
    participant Model
    
    User->>API: POST /api/anomaly/detect
    API->>API: 数据脱敏
    API->>Engine: detect(text, image)
    
    Engine->>Detector: 选择检测器
    
    alt 语义矛盾检测
        Detector->>Model: 提取实体和关系
        Model-->>Detector: 实体列表
        Detector->>RAG: 检索医疗知识
        RAG-->>Detector: 知识片段
        Detector->>Model: NLI 判断矛盾
        Model-->>Detector: 矛盾分数
        Detector->>KG: 验证概念兼容性
        KG-->>Detector: 兼容性结果
    end
    
    alt 逻辑不一致检测
        Detector->>Model: 提取症状、诊断
        Model-->>Detector: 提取结果
        Detector->>KG: 查询标准路径
        KG-->>Detector: 症状→疾病路径
        Detector->>Detector: 计算逻辑一致性
    end
    
    alt 跨模态冲突检测
        Detector->>Detector: 调用 Cross_Modal_Alignment
        Detector->>Detector: 计算一致性分数
        alt 分数 < 0.6
            Detector->>Model: FAPrompt CAP 检测
            Model-->>Detector: 细粒度结果
        end
    end
    
    Detector-->>Engine: 异常列表
    Engine->>Engine: 生成证据链
    Engine->>Engine: 格式化结果
    Engine-->>API: AnomalyDetectionResult
    API-->>User: JSON 响应
```

### 处理流程

**输入处理流程**：
1. 接收医疗报告文本（必需）+ 可选医学影像
2. 数据脱敏：移除患者个人身份信息（姓名、身份证号、地址）
3. 文本预处理：分句、分词、实体识别
4. 影像预处理（如果提供）：归一化、调整大小

**检测流程**：
1. 根据输入类型选择检测器（仅文本 vs 跨模态）
2. 并行执行多个检测器
3. RAG 检索：查询 Milvus 获取相关医疗知识（top_k=3）
4. 知识图谱查询：查询 Neo4j 获取关系路径（max_depth=3）
5. 模型推理：使用 BioMistral 进行语义理解和判断
6. 结果聚合：合并多个检测器的结果
7. 证据链生成：记录推理步骤和知识来源
8. 置信度计算：综合各检测器的置信度

**输出处理流程**：
1. 格式化检测结果为标准 JSON
2. 生成自然语言解释
3. 添加 SNOMED CT/ICD-10 编码引用
4. 记录性能指标（检测时间、内存使用）
5. 返回结果给调用方

## 正确性属性分析（Prework）


### 属性反思（Property Reflection）

在完成初步的可测试性分析后，我对所有标记为"property"的验收标准进行了反思，以识别和消除冗余：

**冗余识别**：

1. **RAG/知识图谱调用验证的冗余**：
   - 2.1（使用 RAG 检索）、2.2（使用 BioMistral）、2.3（查询知识图谱）、3.3（使用 SNOMED CT）、3.4（使用 ICD-10）、4.2（查询症状-疾病路径）、4.3（验证诊断逻辑）
   - 这些属性都是验证系统是否调用了特定组件，可以合并为一个综合属性："检测流程应该调用所有必需的知识增强组件"

2. **证据链完整性的冗余**：
   - 2.4（生成证据链）、8.1（包含推理步骤）、8.2（记录知识来源）、8.3（记录中间结论和置信度）
   - 这些属性都是验证证据链的不同方面，可以合并为一个综合属性："证据链应该包含完整的推理步骤、知识来源和置信度"

3. **解释生成的冗余**：
   - 8.4（生成自然语言解释）、8.5（引用医疗知识条目）、8.6（标注置信度和不确定性）
   - 这些属性都是验证解释的不同方面，可以合并为一个综合属性："解释应该包含自然语言描述、医疗知识引用和置信度标注"

4. **幻觉检测类型的冗余**：
   - 13.2（内在幻觉）、13.3（外在幻觉）、13.4（引用性幻觉）、13.5（逻辑型幻觉）、13.6（行为型幻觉）
   - 这些属性都是验证不同类型的幻觉检测，可以合并为一个综合属性："幻觉检测应该能够识别所有五种类型的幻觉"

5. **生成样本质量的冗余**：
   - 7.3（语法正确但引入矛盾）、7.4（修改诊断使其不符）、7.5（标注类型和位置）、7.6（验证医学合理性）
   - 这些属性都是验证生成样本的质量，可以合并为一个综合属性："生成的异常样本应该保持语法正确、包含目标异常、有完整标注且符合医学合理性"

**保留的独立属性**：

- 1.4（异常类型映射到医疗概念）：独特的映射关系验证
- 1.5（每个类型至少 3 个示例）：数量约束验证
- 1.6（可配置性和标准化格式）：扩展性和互操作性验证
- 2.5（置信度范围 [0, 1]）：数值约束验证
- 3.2（检索至少 3 个知识片段）：数量约束验证
- 4.8（节点数 ≤ 100）：资源限制验证
- 5.3（技能触发时调用 API）：集成验证
- 5.4（技能返回结构化结果）：输出格式验证
- 6.4（成功请求返回 200 和 JSON）：API 契约验证
- 9.1（跨模态检测功能）：功能存在性验证
- 9.2（调用 get_consistency_score）：接口集成验证
- 9.5（分数 < 0.6 标记为冲突）：阈值逻辑验证
- 9.6（识别影像关键发现）：影像分析验证
- 10.6（记录性能指标）：日志记录验证
- 11.1（脱敏 PII）：隐私保护验证
- 11.2（不发送到外部服务）：数据安全验证
- 11.5（日志不包含敏感信息）：日志安全验证
- 12.7（正常报告返回无异常）：往返属性验证
- 13.10（幻觉检测返回结构化结果）：输出格式验证

经过反思，我将原有的 60+ 个可测试验收标准精简为约 25 个独立的正确性属性，消除了冗余并提高了测试的可维护性。

## 正确性属性（Correctness Properties）

*属性是一个应该在系统所有有效执行中保持为真的特征或行为——本质上是关于系统应该做什么的形式化陈述。属性作为人类可读规范和机器可验证正确性保证之间的桥梁。*

### 属性 1：异常类型映射完整性

*对于任意*异常类型，系统应该能够将其映射到 Medical_Knowledge_Base 中的相关医疗概念（SNOMED CT 或 ICD-10 编码）

**验证：需求 1.4**

### 属性 2：异常类型示例充分性

*对于任意*异常类型，系统应该提供至少 3 个典型示例用于验证

**验证：需求 1.5**

### 属性 3：异常检测结果标准化

*对于任意*异常检测结果，应该包含标准化格式（异常类型、位置、置信度、证据链），且置信度范围为 [0, 1]

**验证：需求 1.6, 2.5**

### 属性 4：知识增强组件调用完整性

*对于任意*异常检测请求，系统应该调用所有必需的知识增强组件（RAG 检索、BioMistral 分析、知识图谱查询、SNOMED CT/ICD-10 标准化）

**验证：需求 2.1, 2.2, 2.3, 3.3, 3.4, 4.2, 4.3**

### 属性 5：证据链完整性

*对于任意*检测到的异常，生成的证据链应该包含完整的推理步骤、知识来源（RAG/知识图谱）和每步的中间结论及置信度

**验证：需求 2.4, 8.1, 8.2, 8.3**

### 属性 6：RAG 检索数量约束

*对于任意*异常检测请求，RAG 系统应该检索至少 3 个相关医疗知识片段（除非知识库中相关内容不足）

**验证：需求 3.2**

### 属性 7：知识图谱节点数量限制

*对于任意*知识图谱查询，返回的节点数应该不超过 100 个，以防止内存溢出

**验证：需求 4.8**

### 属性 8：Agent 技能触发正确性

*对于任意*包含触发关键词的查询，Anomaly_Skill 被触发时应该调用 Detection_API 执行异常检测

**验证：需求 5.3**

### 属性 9：Agent 技能返回结构完整性

*对于任意*技能调用，返回结果应该包含结构化信息（异常类型、位置、Evidence_Chain、Confidence_Score）

**验证：需求 5.4**

### 属性 10：API 成功响应契约

*对于任意*成功的 API 请求，应该返回 HTTP 200 状态码和 JSON 格式结果

**验证：需求 6.4**

### 属性 11：半合成异常样本质量

*对于任意*生成的半合成异常样本，应该保持语法正确、包含目标异常类型、有完整标注（类型和位置）且符合医学合理性定义

**验证：需求 7.3, 7.4, 7.5, 7.6**

### 属性 12：解释生成完整性

*对于任意*异常检测结果，生成的解释应该包含自然语言描述、具体的医疗知识条目引用（SNOMED CT/ICD-10）和置信度标注及不确定性说明

**验证：需求 8.4, 8.5, 8.6**

### 属性 13：跨模态冲突检测触发

*对于任意*同时提供医学影像和文本报告的输入，系统应该执行跨模态冲突检测

**验证：需求 9.1**

### 属性 14：跨模态一致性接口调用

*对于任意*跨模态检测请求，系统应该调用 Cross_Modal_Alignment 模块的 get_consistency_score 接口

**验证：需求 9.2**

### 属性 15：跨模态冲突阈值判断

*对于任意*一致性分数低于 0.6 的影像-文本对，系统应该标记为潜在跨模态冲突

**验证：需求 9.5**

### 属性 16：影像关键发现识别

*对于任意*医学影像输入，系统应该识别关键医学发现并与报告描述进行对比

**验证：需求 9.6**

### 属性 17：性能指标日志记录

*对于任意*检测任务，系统应该记录性能指标（检测时间、内存使用、GPU 利用率）到日志文件

**验证：需求 10.6**

### 属性 18：患者信息脱敏

*对于任意*包含患者个人身份信息（姓名、身份证号、地址）的输入，处理后的数据应该不包含这些信息

**验证：需求 11.1**

### 属性 19：数据本地处理

*对于任意*医疗报告处理请求，系统不应该将原始内容发送到外部 API 或云服务

**验证：需求 11.2**

### 属性 20：日志隐私保护

*对于任意*日志记录，应该不包含患者敏感信息

**验证：需求 11.5**

### 属性 21：正常报告往返属性

*对于任意*正常医疗报告（不包含异常），异常检测应该返回无异常结果或空异常列表

**验证：需求 12.7**

### 属性 22：幻觉检测类型完整性

*对于任意*包含特定类型幻觉的文本，系统应该能够正确识别该类型（内在、外在、引用性、逻辑型、行为型）

**验证：需求 13.2, 13.3, 13.4, 13.5, 13.6**

### 属性 23：幻觉检测返回结构完整性

*对于任意*幻觉检测请求，返回结果应该包含结构化信息（幻觉类型、位置、VERITAS 评分、Evidence_Chain）

**验证：需求 13.10**

## 错误处理


### 错误类型和处理策略

#### 1. 输入验证错误

**错误场景**：
- 空文本输入
- 无效的影像格式
- 缺少必需参数

**处理策略**：
- 返回 HTTP 400 Bad Request
- 提供详细的错误描述和修正建议
- 记录错误日志（不包含敏感信息）

**示例响应**：
```json
{
  "error": "InvalidInput",
  "message": "医疗报告文本不能为空",
  "details": {
    "field": "text",
    "constraint": "non-empty"
  }
}
```

#### 2. 资源不足错误

**错误场景**：
- GPU 内存不足
- 检索结果不足（< 3 个）
- 知识图谱查询超时（> 5 秒）

**处理策略**：
- 记录警告日志
- 降低置信度分数
- 返回部分结果并标注不完整性
- 对于严重资源不足，返回 HTTP 503 Service Unavailable

**示例响应**：
```json
{
  "anomalies": [...],
  "overall_confidence": 0.45,
  "warnings": [
    {
      "type": "InsufficientEvidence",
      "message": "RAG 检索结果不足，置信度已降低"
    }
  ]
}
```

#### 3. 超时错误

**错误场景**：
- 单个检测任务超过 30 秒
- 知识图谱查询超过 5 秒

**处理策略**：
- 终止任务
- 返回已完成的部分结果
- 记录超时日志
- 返回 HTTP 504 Gateway Timeout

**示例响应**：
```json
{
  "error": "Timeout",
  "message": "检测任务超时（30 秒），已返回部分结果",
  "partial_results": {
    "completed_detectors": ["semantic_contradiction"],
    "pending_detectors": ["logical_inconsistency", "cross_modal_conflict"]
  }
}
```

#### 4. 模型加载错误

**错误场景**：
- BioMistral 模型加载失败
- FAPrompt 模型不可用
- Cross_Modal_Alignment 模块连接失败

**处理策略**：
- 降级到可用的检测器
- 记录错误日志
- 返回 HTTP 500 Internal Server Error
- 提供降级服务说明

**示例响应**：
```json
{
  "error": "ModelUnavailable",
  "message": "跨模态检测模型不可用，仅提供文本异常检测",
  "available_detectors": ["semantic_contradiction", "logical_inconsistency"],
  "unavailable_detectors": ["cross_modal_conflict"]
}
```

#### 5. 外部依赖错误

**错误场景**：
- Milvus 连接失败
- Neo4j 连接失败
- SNOMED CT/ICD-10 知识库不可用

**处理策略**：
- 重试机制（最多 3 次）
- 降级到可用的知识源
- 记录错误日志
- 返回 HTTP 503 Service Unavailable

**示例响应**：
```json
{
  "error": "DependencyUnavailable",
  "message": "知识图谱服务暂时不可用，已使用 RAG 检索替代",
  "fallback_strategy": "rag_only"
}
```

### 错误恢复机制

1. **自动重试**：对于临时性错误（如网络超时），自动重试最多 3 次
2. **降级服务**：当部分组件不可用时，提供降级服务而非完全失败
3. **缓存机制**：缓存常用的知识检索结果，减少对外部依赖的依赖
4. **熔断器模式**：当某个组件持续失败时，暂时跳过该组件，避免级联失败

## 测试策略

### 双重测试方法

本模块采用单元测试和属性测试（Property-Based Testing）相结合的策略：

**单元测试**：
- 验证特定示例和边缘情况
- 测试集成点（RAG、知识图谱、模型）
- 测试错误处理逻辑
- 测试 API 端点

**属性测试**：
- 验证通用属性在所有输入下保持为真
- 使用随机生成的输入进行大规模测试
- 最小迭代次数：100 次/属性
- 标签格式：**Feature: fine-grained-anomaly-detection, Property {number}: {property_text}**

### 测试配置

**属性测试配置**：
```python
# 使用 Hypothesis 进行属性测试
from hypothesis import given, settings
from hypothesis import strategies as st

@settings(max_examples=100)  # 最小 100 次迭代
@given(
    text=st.text(min_size=10, max_size=1000),
    anomaly_type=st.sampled_from(["semantic_contradiction", "logical_inconsistency"])
)
def test_property_3_result_standardization(text, anomaly_type):
    """
    Feature: fine-grained-anomaly-detection
    Property 3: 异常检测结果标准化
    
    对于任意异常检测结果，应该包含标准化格式
    """
    result = engine.detect(text, anomaly_types=[anomaly_type])
    
    # 验证结果结构
    assert "anomalies" in result
    assert "overall_confidence" in result
    
    # 验证每个异常的结构
    for anomaly in result["anomalies"]:
        assert "type" in anomaly
        assert "location" in anomaly
        assert "confidence" in anomaly
        assert "evidence_chain" in anomaly
        
        # 验证置信度范围
        assert 0.0 <= anomaly["confidence"] <= 1.0
```

### 测试数据

**测试样本来源**：
- CBLUE：中文医疗文本，用于仅文本异常类型测试
- IU X-Ray：影像+报告，用于跨模态冲突端到端测试
- 半合成异常样本：使用对抗性改写生成

**测试套件组成**：
- 至少 20 个标注的异常样本
- 每种异常类型至少 5 个样本
- 所有样本经过脱敏处理
- 半合成异常样本除用于构造测试集外，用于异常检测模型的鲁棒性评估（用对抗样本测试模型对未知异常模式的泛化能力）

### 测试覆盖目标

- 单元测试覆盖率：> 80%
- 属性测试覆盖：所有 23 个正确性属性
- 集成测试：RAG、知识图谱、跨模态对齐
- 端到端测试：完整的检测流程

### 性能测试

**性能指标**：
- 仅文本检测：< 2 秒（不含深度图谱遍历）
- 跨模态检测：< 5 秒
- 批量检测（10 个报告）：< 20 秒
- 内存占用：8GB GPU（仅文本）、12GB GPU（跨模态）

**性能测试方法**：
- 使用 pytest-benchmark 进行性能测试
- 监控 GPU 内存使用
- 记录检测时间分布
- 识别性能瓶颈

## 部署考虑

### 环境要求

**硬件要求**：
- GPU：8GB（仅文本）或 12GB+（跨模态）
- CPU：8 核心+
- 内存：16GB+
- 存储：50GB+（模型和知识库）

**软件依赖**：
- Python 3.10+
- PyTorch 2.0+
- CUDA 12.1+（GPU 模式）
- Milvus 2.3+
- Neo4j 5.0+

### 配置管理

**配置文件结构**：
```yaml
# config/anomaly_detection.yaml

detection:
  enabled_types:
    - semantic_contradiction
    - logical_inconsistency
    - cross_modal_conflict
  
  confidence_threshold: 0.6
  timeout_seconds: 30
  
models:
  biomistral:
    path: "models/BioMistral-7B"
    quantization: "int8"  # "int8", "fp16", "fp32"
    device: "cuda"
  
  faprompt:
    enabled: true
    model_path: "models/FAPrompt"
  
rag:
  milvus:
    host: "localhost"
    port: 19530
    collection: "medical_documents"
  
  top_k: 3
  min_relevance: 0.5

knowledge_graph:
  neo4j:
    uri: "bolt://localhost:7687"
    user: "neo4j"
    password: "${NEO4J_PASSWORD}"
  
  max_depth: 3
  max_nodes: 100
  query_timeout: 5

agent:
  anomaly_skill:
    trigger_keywords:
      - "异常"
      - "矛盾"
      - "不一致"
      - "冲突"
  
  hallucination_skill:
    trigger_keywords:
      - "幻觉"
      - "虚构"
      - "不真实"

privacy:
  enable_pii_removal: true
  encrypt_storage: true
  log_sensitive_info: false

performance:
  batch_size: 10
  enable_cache: true
  log_metrics: true
```

### 扩展性设计

**与 Open_Set_Detection 的接口约定**：
- 异常检测结果格式（含异常类型、位置、置信度/异常分数、证据链）与 Open_Set_Detection 模块的输入契约保持一致，具体字段在接口文档中定义，便于开放集模块消费本模块输出

**模块化架构**：
- 各检测器独立实现，可单独部署
- 支持水平扩展（多实例部署）
- 支持异步处理（消息队列）

**分布式部署**：
- 检测器可部署在不同节点
- 使用负载均衡分发请求
- 共享 Milvus 和 Neo4j 实例

**监控和日志**：
- 集成 Prometheus 监控
- 使用 ELK 栈进行日志聚合
- 实时性能指标仪表板

## 实施阶段建议

与根目录规划对齐的实施顺序：

1. **阶段一**：复现/集成 FAPrompt，实现零样本异常检测与跨模态 CAP
2. **阶段二**：结合主项目 RAG（Milvus）、SNOMED CT、ICD-10 设计 RAG+LLM 医疗专用检测流程（语义矛盾、逻辑不一致）
3. **阶段三**：接入知识图谱（Neo4j）、GraphRAG 与 Agentic Traversal，实现逻辑不一致的图推理与多步异常发现
4. **阶段四**：集成幻觉检测（五类幻觉、VERITAS）、半合成生成器与 Agent Skill（Anomaly_Skill、Hallucination_Detection_Skill）

## 总结

本设计文档详细描述了细粒度异常检测功能模块的架构、组件、接口和实现策略。核心设计决策包括：

1. **模块化架构**：各检测器独立实现，支持按需加载和扩展
2. **知识增强**：深度集成 RAG、知识图谱和医疗知识库
3. **GraphRAG 自实现**：基于 Milvus+Neo4j 实现，针对医疗场景优化
4. **双重测试策略**：单元测试 + 属性测试，确保全面覆盖
5. **隐私保护**：数据脱敏、本地处理、加密存储
6. **可扩展性**：支持分布式部署、水平扩展，以及与 Open_Set_Detection 的结果格式契约

该模块将为医疗报告分析系统提供可靠的异常检测能力，支持语义矛盾、逻辑不一致、跨模态冲突和幻觉检测，并通过完整的证据链提供可解释的检测结果。
