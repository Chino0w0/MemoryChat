# MemoryChat 演示看板：架构、数据流与模型文件分布

> **录屏用法**：先在浏览器 `http://127.0.0.1:5173` 演示完功能，再把本文件开**预览全屏**从上往下滑着讲即可（按 `Ctrl+Shift+V` 在 VS Code 里打开 Markdown 预览）。
>
> **建议节奏**：架构与数据流（1.5 分钟）→ 模型与文件分布（1.5 分钟）→ 点开 3 个核心代码文件（3 分钟）→ 底部 4 张评测图（1 分钟）。

---

## 1. 系统整体架构图（对着这张讲“不是调 API 套壳”）

![MemoryChat 系统整体架构图](./system_architecture.png)

**对着图直接说的 3 句话：**
1. **上层（交互与持久化）**：左边是 React + TypeScript 网页端，中间是 FastAPI 后端（REST + SSE 流式），右边是本地 SQLite（`memorychat.db` 存对话/画像/FTS5，`attachments.db` 存图片）。
2. **中层（核心协同与记忆）**：`ContextBuilder` 负责把不变的 `关于我.md` 放稳定前缀、把动态召回放当前轮；`SpaceHybridIndex` 做 `FTS5 + BGE + RRF` 混合检索；`MemoryGate` 拦截闲聊与第三人称干扰；`TurnOrganizer` 静默学习并强制附带原文 `source_quote`。
3. **下层（大小模型分工）**：**本地小模型**在 CPU 上毫秒级做门控和向量检索，**大模型**（DeepSeek / OpenAI 兼容 / Ollama）只负责流式对话和被门控放行后的结构化整理。

---

## 2. 一轮对话全链路数据流（讲清楚“发一句话后台发生了什么”）

```mermaid
sequenceDiagram
  actor U as 用户（前端网页）
  participant API as FastAPI /api/chat/stream
  participant CB as ContextBuilder
  participant HYB as SpaceHybridIndex + BGE
  participant LLM as 大模型（主聊/整理）
  participant GATE as MemoryGate (LR / RBT3)
  participant ORG as TurnOrganizer
  participant DB as SQLite v3

  U->>API: 发送消息（可选图片/性格/语气）
  API->>CB: 请求组装上下文（按当前性格隐藏维度）
  CB->>HYB: 查相关历史片段与参考资料
  HYB->>DB: FTS5 词法 + bge-small-zh-v1.5 语义（RRF 融合）
  DB-->>CB: 返回授权且命中的片段 + 原话
  CB-->>API: 稳定前缀（关于我.md 热缓存）+ 后置 turn_recall
  API->>LLM: 流式生成（SSE 分离 reasoning_delta 与 text_delta）
  LLM-->>U: 实时显示思考折叠卡与回复正文
  Note over API,ORG: 回复保存后进入后台记忆协同
  API->>GATE: 判别本轮属于 skip / episodic / profile
  alt 判定为闲聊或第三人称干扰（skip）
    GATE-->>U: 提示「门控拦截闲聊 · 省去大模型整理」（省 Token！）
  else 判定有长期价值（non-skip）
    GATE->>ORG: 放行进入结构化整理
    ORG->>LLM: 请求提炼画像（原地合并 + 逐字 source_quote）
    ORG->>DB: 写入关于我.md / episodes
    ORG-->>U: 推送轻回执 + 原话溯源 + 一键撤销
  end
```

---

## 3. 全部模型与权重文件分布（真实路径与体积）

> **注意**：`models/` 和 `backend/data/` 都在 `.gitignore` 里（体积大且含隐私数据），**不要**把真实 `memorychat.db` 或备份 ZIP 打进提交包。

| 模型角色 | 模型名称 | 权重/缓存真实路径 | 体积 | 推理代码 | 训练/下载脚本 |
|---|---|---|---|---|---|
| **本地语义嵌入小模型** | `bge-small-zh-v1.5`（512 维） | `models/bge-small-zh-v1.5/`（`model.safetensors` `91.39 MB` / `pytorch_model.bin` `91.40 MB` / `tokenizer.json` `0.42 MB` / `vocab.txt` `0.10 MB`） | ~183 MB（双格式） | `backend/ml/embedder.py` + `backend/ml/bge_torch.py` | `ml_experiments/download_base_models.py` |
| **本地门控小模型 A（基线）** | `MemoryGate-LR`（TF-IDF + 逻辑回归） | `backend/data/memory_gate.joblib` | `1.59 MB` | `backend/ml/memory_gate.py` | `ml_experiments/train_memory_gate.py` |
| **本地门控小模型 B（深度学习）** | `MemoryGate-RBT3`（微调 3 层中文 BERT） | `backend/data/memory_gate_rbt3/memory_gate_rbt3.pt` + `config.json` + `vocab.txt`（`0.12 MB`） | `146.93 MB` | `backend/ml/gate_service.py`（纯 PyTorch 加载，不依赖 `transformers`） | `ml_experiments/train_rbt3_torch.py` |
| **云端/本地大模型** | DeepSeek / OpenAI 兼容 / Ollama | 不存本地权重（由 `模型与密钥` 配置 API 地址，密钥仅存本地 SQLite） | 外部调用 | `backend/llm/provider.py` | — |

**切换门控小模型命令（PowerShell）：**

```powershell
# 启动时通过环境变量切换 lr / rbt3（当前运行中的服务已激活 rbt3）
$env:MEMORYCHAT_GATE_BACKEND = 'rbt3'   # 或 'lr'
python -B -m uvicorn main:app --host 127.0.0.1 --port 8000
```

---

## 4. 项目整体目录与核心代码分布（讲代码时按此点开）

```text
MemoryChat/
├── models/
│   └── bge-small-zh-v1.5/            # 本地中文语义嵌入权重（纯 PyTorch CPU 推理）
├── backend/
│   ├── main.py                       # FastAPI 入口：装配嵌入、门控、检索、整理器与路由
│   ├── ml/                           # 【本地小模型层】
│   │   ├── bge_torch.py              #   纯 PyTorch 实现 BGE 推理（免装 transformers）
│   │   ├── embedder.py               #   512 维向量封装 + 查询向量 LRU 热缓存 + 降级兜底
│   │   ├── memory_gate.py            #   MemoryGate-LR（TF-IDF + 逻辑回归 3 分类）
│   │   └── gate_service.py           # ★ 核心讲解1：LR/RBT3 双后端、第三人称过滤、短确认拼接、概率分裂修复
│   ├── memory/                       # 【记忆协同引擎层】
│   │   ├── hybrid_index.py           # ★ 核心讲解2：SQLite FTS5 + BGE 向量 + RRF 融合检索
│   │   ├── context_builder.py        # ★ 核心讲解3：KV 缓存动静分离（0% → 97.72%）+ 关于我.md 热缓存
│   │   ├── turn_organizer.py         #   静默学习、原地合并、source_quote 逐字回切
│   │   └── doc_chunker.py / recall.py / pipeline.py
│   ├── db/                           # 【本地持久化层（schema v3）】
│   │   ├── repos/conversations_repo.py # delete_message 事务级联撤回经历/派生笔记/过期摘要
│   │   └── attachments_store.py      #   独立 attachments.db 图片隔离 + 魔数字节校验 + 编辑重发解绑复用
│   ├── routers/                      # 【API 与流式层】
│   │   ├── chat.py                   #   SSE 流式：reasoning_delta / text_delta 分流 + 密钥脱敏
│   │   ├── backup.py                 #   GET /api/backup/export 热一致性 ZIP 快照导出
│   │   └── api.py / conversations.py / spaces.py / documents.py / providers.py / health.py
│   ├── llm/provider.py               #   多服务商兼容 + 流式密钥回显 fail-closed 拦截
│   └── data/                         #   运行期本地数据（不进 Git/提交包）
│       ├── memorychat.db             #     主库（user_version = 3）
│       ├── memory_gate.joblib        #     LR 门控权重（1.59 MB）
│       ├── memory_gate_rbt3/         #     RBT3 门控权重（146.93 MB）
│       └── attachments/              #     独立 attachments.db 与上传图片
├── frontend/src/
│   ├── components/chat/              #   MessageList（粘性滚动）、MessageRow（编辑/重试/思考折叠卡）、ChatComposer（/ 快捷指令）
│   ├── components/memory/            #   SpaceNotebookTab & AboutMeReaderModal（关于我.md 与原话溯源）
│   ├── components/ModelSettings.tsx  #   多模型极速接入 + 导出本地备份（ZIP）按钮
│   ├── slashCommands.ts              #   6 条纯前端快捷指令模板
│   └── store/slices/                 #   conversationSlice / spaceSlice / providerSlice
├── ml_experiments/                   # 【数据集、训练与离线评测流水线】
│   ├── data/                         #   train / dev / test / dulemon_eval_sessions.jsonl
│   ├── train_memory_gate.py          #   训练 LR 门控
│   ├── train_rbt3_torch.py           #   微调 RBT3 门控
│   ├── eval_pipeline.py / eval_space_regression.py
│   └── reports/                      #   4 份 JSON 指标 + 4 张高清评测图（charts/）
└── docs/report/                      # 【今日结课交付】报告 .docx/.md + 本展示看板 + 口播稿
```

---

## 5. 实验评测 4 张真图（对着讲“大小模型各自效果、优势与不足”）

### 图 1：门控小模型混淆矩阵（LR vs RBT3 vs 规则基线）
![门控混淆矩阵](../../ml_experiments/reports/charts/01_gate_confusion_matrix.png)
- **结论**：500 测试集 / 115 难负例零泄漏对比：规则基线 Macro-F1 `0.8668`（难负例拦截 `70.4%`）→ **`MemoryGate-LR` `0.9576`（难负例 `98.3%`，CPU P50 `2.85 ms`）**、**微调 `RBT3` `0.9315`（难负例 `91.3%`，CPU P50 `8.56 ms`）**。

### 图 2：门控阈值权衡曲线
![门控阈值曲线](../../ml_experiments/reports/charts/02_gate_threshold_curve.png)
- **结论**：门控阈值决定了“误杀有用记忆”和“多调大模型浪费 Token”的平衡，系统同时结合 `RBT3` 概率分裂死区修复避免高置信非闲聊被误扔进 `skip`。

### 图 3：检索策略对比（关键词 vs 向量 vs BGE+FTS5 混合）
![检索策略对比](../../ml_experiments/reports/charts/03_retrieval_comparison.png)
- **结论**：混合检索（RRF）兼顾了语义泛化（问“怎么排查端口冲突”）与字面精确（`EADDRINUSE`、`8012` 报错码不漏掉）。

### 图 4：空间协同成本节省与准确率
![空间协同成本与准确率](../../ml_experiments/reports/charts/04_synergy_cost_and_accuracy.png)
- **结论**：40 组空间协同回归 **40/40 通过**（`100%` 召回、`100%` 跨空间零串扰、`100%` 无依据零误召回），门控拦截省去 **`57.5%`** 后台整理大模型调用；同时配合 `ContextBuilder` 动静分离把多轮 KV 前缀缓存命中率从 **`0%` 提升至 `97.72%`**。

> **大模型 vs 小模型一句话对比收尾**：**大模型**理解与表达强，但慢、贵、易把闲聊瞎写进记忆；**本地小模型**毫秒级、零 API 成本、离线可控，但无法独立做开放式生成与复杂推理——所以**“小模型守门检索 + 大模型生成整理 + 用户透明审计”**各取所长。
