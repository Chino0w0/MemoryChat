# 计算机应用综合实习报告

## 基于大小模型协同的透明长期记忆对话系统 MemoryChat 的设计与实现

- 学院：华南农业大学数学与信息学院
- 指导老师：梁 云
- 班级：计算机2班；姓名：王良辰；学号：202325310220；专业：计算机科学与技术
- GitHub 仓库：https://github.com/Chino0w0/MemoryChat
- 提交时间：2026 年 12 月 20 日

> 本文为 Markdown 正本。量化指标只取自 `ml_experiments/reports/*.json` 与 `docs/06-实机养号与记忆系统评测报告.md`。整库 ZIP 备份、`/` 快捷指令、`source_quote` 透出列为今日轻增强说明，不把未在 JSON 中量化的计划项冒充实验结果。

## 评分表

- 学院：数学与信息学院
- 实习类型：☑综合性
- 自我评价：项目完成需求分析、架构设计、前后端实现、数据库持久化、大小模型协同、接口参数校验、离线与真机实证闭环。核心创新是将 MemoryGate-LR/RBT3、`bge-small-zh-v1.5 + SQLite FTS5` 混合检索和可读可撤销的 `关于我.md` 画像结合，并用 KV 前缀缓存动静分离降低多轮成本。代码模块化组织，核心函数有中文注释，REST/SSE 参数和返回事件逐项说明；评测覆盖门控 F1、难负例拦截、空间隔离、原话回捞、成本节省和真机记忆演化。全部设计、实现、调试和材料由本人独立完成，并对未达门禁的性能项如实记录。

## 目录页说明

在 Word 中右键目录并选择“更新域”，或选择“引用 → 更新目录”，生成准确页码。DOCX 已插入 TOC 域。

# 一、系统程序分析

## 1.1 需求分析

MemoryChat 面向需要长期、可控、可解释记忆的个人用户，支持多模型接入、流式对话、长期偏好自动学习、原文溯源、记忆撤销、多个 AI 性格及维度隔离、参考资料检索、多模态图片和推理过程折叠展示。系统重点回答什么内容值得记住、如何精确找回、如何证明没有把第三人称噪声写入画像。

## 1.2 可行性分析

FastAPI、React、SQLite、PyTorch CPU 和 python-docx 均已具备；项目不依赖外部向量数据库，门控与检索可本地运行；API Key 只保存于本机 SQLite，图片独立存储，数据库为 schema v3。实验表明本地小模型可在毫秒级完成门控与向量查询，大模型只在生成或整理时调用。

## 1.3 运行环境

### 1.3.1 硬件

| 项目 | 环境 |
|---|---|
| 操作系统 | Microsoft Windows 11 专业版 10.0.26300 |
| CPU | 13th Gen Intel Core i7-13700H，14 核 20 线程 |
| 内存 | 15.6 GB RAM |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

### 1.3.2 软件

| 软件/库 | 版本或来源 |
|---|---|
| Python | 3.14.3（space_synergy_regression.json） |
| Node.js / npm | v22.19.0 / 11.19.0 |
| 后端 | FastAPI >=0.124.2；Uvicorn >=0.38.0；Pydantic >=2.12.5 |
| 机器学习 | NumPy >=2.5.2；scikit-learn >=1.8.0；joblib >=1.5.3 |
| 前端 | React ^18.3.1；TypeScript ^5.6.3；Vite ^6.0.3；Vitest ^2.1.8；Zustand ^5.1.0 |
| 报告工具 | python-docx 1.2.0；matplotlib 3.10.9 |

# 二、系统设计与实现

## 2.1 系统整体框架

系统采用“前端交互—FastAPI 编排—本地小模型门控/检索—外部或本地大模型生成—SQLite 持久化”的分层结构。ContextBuilder 将稳定 system 前缀与每轮动态 `<turn_recall>` 分离；MemoryGate 先判断是否值得整理；SpaceHybridIndex 融合 FTS5、BGE 和原话回捞；TurnOrganizer 更新 `关于我.md` 与 episodes。

## 2.2 系统核心模块

1. **MemoryGate 双后端**：LR 使用多粒度 TF-IDF + balanced L2 LogisticRegression；RBT3 使用本地三层中文 BERT，共享短确认拼接、第三人称过滤和概率分裂死区修复。
2. **混合检索**：`bge-small-zh-v1.5` 负责语义向量，SQLite FTS5 负责精确词元，RRF 汇合排序；报错码和原话使用 `exact_query_tokens` 回捞。
3. **ContextBuilder 缓存**：画像与滚动摘要留在稳定 system 前缀，动态召回只放当前轮 `<turn_recall>`，并按空间、版本和查询向量做 LRU 热缓存。
4. **TurnOrganizer 静默学习**：短轮原话直摘、长轮压缩，`source_quote` 精确回切原文，同主题优先 replace，支持撤销。
5. **多模态与 P0.1**：附件独立存储，纯文本模型收到图片时优雅降级；P0.1 完成消息删除、编辑重发、重生成、reasoning SSE、粘性滚动和折叠卡。今日轻增强按计划包含整库 ZIP 备份、`/` 快捷指令和 `source_quote` 前端透出，未将计划项混入历史 JSON 指标。

## 2.3 核心 REST/SSE 接口与参数说明

| 方法 | 路径 | 核心参数 | 返回格式/用途 |
|---|---|---|---|
| GET | `/api/health` | 无 | JSON 健康状态 |
| GET/POST | `/api/providers` | id,name,base_url,models,api_key_action | Provider JSON；Key 仅本机保存 |
| POST | `/api/providers/test` | provider_id,base_url,probe_mode,model | JSON 探测结果 |
| GET/POST | `/api/conversations` | space_id,title,active_model,memory_enabled,preset_id | 会话 JSON |
| PATCH/DELETE | `/api/conversations/{conv_id}` | title,active_model,memory_enabled,preset_id | 更新或 deleted JSON |
| GET | `/api/conversations/{conv_id}/messages` | conv_id | 消息数组及附件 |
| DELETE | `/api/conversations/{conv_id}/messages/{message_id}` | include_following,keep_attachments | 删除 ID、保留附件 ID |
| POST | `/api/chat/stream` | conversation_id,content,attachment_ids,top_k,threshold,persona_style,tone_style,excluded_note_ids,auto_apply_notes | SSE：memory_context/reasoning_delta/text_delta/tool_call/done/error |
| POST/GET/DELETE | `/api/attachments/{att_id}` | filename,mime_type,data_base64,width,height,conversation_id | 附件 JSON 或图片二进制 |
| GET/POST/PATCH/DELETE | `/api/spaces/{space_id}/documents` | filename,content 或 is_enabled | 参考资料分块与启停 |
| GET/POST/PATCH/DELETE | `/api/spaces`、`/api/spaces/{space_id}/notes` | name,description,content,source_quote | 空间、画像、建议、episodes JSON |

## 2.4 核心算法与注释规范

关键逻辑采用“先过滤、再分类、后检索、最后整理”。注释说明数据流向、边界条件和失败时的安全策略：

```python
# 动态召回只放当前用户消息前，保持 system 前缀逐字节稳定，提升 KV 命中率。
dynamic_user_context = build_turn_recall(query, top_k=top_k)

# profile 与 episodic 合计概率足够高时，即使单类未过阈值也不能直接 skip。
if profile_prob + episodic_prob >= max(threshold, 0.80) and best_prob > skip_prob:
    gate_label = best_memory_label
```

# 三、功能展示与大小模型对比评测

## 3.3 大模型与小模型对比评测

| 指标 | 规则基线 | MemoryGate-LR | RBT3 | 方案 A 离线协同 |
|---|---:|---:|---:|---:|
| 测试 Macro-F1 | 0.8668 | 0.9576 | 0.9315 | 1.0000（40/40 严格通过） |
| 测试准确率 | 0.8580 | 0.9620 | 0.9340 | — |
| 难负例拦截率 | 70.4% | 98.3% | 91.3% | — |
| 单轮 P95 延迟 | 0.0013 ms | 3.8469 ms | 14.9155 ms | BGE 5.755 ms |

大模型适合开放式生成与结构化总结，小模型适合低成本过滤、分类、向量化和检索排序。方案 A 画像召回率 0.916，整理调用节省 79.6%，总 token 节省 64.5%。

图表：`01_gate_confusion_matrix.png`、`02_gate_threshold_curve.png`、`03_retrieval_comparison.png`、`04_synergy_cost_and_accuracy.png`。

# 四、总结

个人记忆系统的难点在于定义记忆边界、保持可解释性并用实证验证演化是否可靠。小模型将大模型从每轮硬抽取中解放出来，SQLite 提供可审计、可撤销和可迁移的数据主权。

排查复盘：KV 前缀缓存从 0.0%（0/6,682）提升到 97.72%（6,528/6,680）；RBT3 概率分裂死区通过合并 profile/episodic 概率修复；SSE 推理流使用 fail-closed 密钥回显拦截；P0 维度隔离泄漏修复后按性格可见性隔离与未知拒答达到 100%。

不足与改进：不同文档存在性能口径差异，本报告按指定 JSON 与实机报告优先，未将目标值当作实测值；后续优化万级向量索引、滚动摘要二次折叠、CI 黄金集与实机截图。

# 附录 1——录制视频

视频文件名 `202325310220王良辰`，成片总时长约 10 分 26 秒（12 秒露脸开场 + 10 分 13 秒无黑边演示与讲解）。GitHub 仓库：https://github.com/Chino0w0/MemoryChat。

# 附录 2——源代码

`backend/ml/gate_service.py` 负责 LR/RBT3 门控；`backend/memory/hybrid_index.py` 负责 BGE+FTS5+RRF；`backend/memory/context_builder.py` 负责缓存；`backend/memory/turn_organizer.py` 负责静默学习与原话溯源；`backend/routers/chat.py` 负责 SSE；`frontend/src/store/slices/conversationSlice.ts` 负责消息操作。
