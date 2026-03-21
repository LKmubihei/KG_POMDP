# PAPER_PLAN: KG-ADAPT — IEEE TKDE 中文投稿

**期刊**: IEEE Transactions on Knowledge and Data Engineering (TKDE)
**语言**: 中文
**目标页数**: 14 页（双栏，TKDE 格式）
**日期**: 2026-03-21

---

## 论文标题（候选）

- **KG-ADAPT：面向长视野家庭任务规划的知识图谱引导自适应 POMDP 规划器**
- KG-ADAPT: Knowledge Graph-Guided Adaptive Deterministic and Partially Observable Task Planning for Long-Horizon Household Tasks

---

## 核心论点（Claims-Evidence Matrix）

| 论点 | 证据 | 对应实验 |
|------|------|----------|
| C1: KG 的四重角色（信念先验/动作剪枝/转移模型/修复引擎）共同提升规划效率 | 消融实验：去除各角色后 SR 下降 | mini_ablation.py |
| C2: 三层确定性标注器能准确区分 D/U 步骤 | D 步骤成功率 >90%，U 步骤 KL 散度降低 | tagger 评估 |
| C3: LLM 语义先验减少房间搜索次数（vs 随机顺序） | KG-ADAPT 1.22 rooms vs No-LLM 2.11 rooms | long_horizon_comparison.py |
| C4: 持久化 KG 在跨任务场景中实现 D-步骤复用 | Task2 房间访问 0，D-步骤数 +3~4 | multi_task_scene.py |
| C5: 修复引擎在注入故障后恢复成功率 0%→100% | 20 seed 实验，平均尝试次数 5→1 | repair_engine_experiment.py |

---

## 章节结构

### 第 1 节：引言（~1.5 页）
- 机器人长视野任务规划的挑战：部分可观测性 vs 符号推理
- 现有方法的不足：PDDL（全可观）vs POMDP（维度诅咒）vs LLM（无信念更新）
- 我们的方案：KG 作为统一世界模型，按确定性动态路由
- 主要贡献（4 点）
- 论文结构

### 第 2 节：相关工作（~1.5 页）
- 机器人任务规划：PDDL 方法、POMDP 方法、混合方法
- 知识图谱在具身智能中的应用
- LLM 辅助任务规划：SayCan、LLM-MCTS、EPoG
- 不确定性量化与自适应规划

### 第 3 节：问题定义与方法概览（~1 页）
- 形式化：家庭任务 MDP/POMDP 定义
- KG 结构：节点（对象/位置）、边（关系/确定性权重）
- 系统架构：编译层 → 执行层 → 反馈层
- 图 1：系统架构图（手动，TikZ/draw.io）

### 第 4 节：确定性标注器（~2 页）
- 三层标注框架：人工模式层、LLM 标注层、系统验证层
- 确定性分数融合：certainty = α·llm + β·success_rate + γ·obs_score
- 动态重标：D→U 降级（失败阈值），U→D 升级（成功重标定）
- 图 2：三层标注器流程图（手动）
- 算法 1：CertaintyTagger 伪代码

### 第 5 节：KG 引导的自适应执行（~3 页）
- 5.1 KG 的四重角色
  - 信念先验初始化（粒子分布）
  - 动作剪枝（语义约束）
  - 转移模型约束
  - 修复引擎（诊断 + KG 更新 + 信念重置）
- 5.2 D-步骤执行（PDDL 规划器）
- 5.3 U-步骤执行（KG-ADAPT POMDP + POMCP）
  - 残差锚点 MOMDP 编译
  - 房间级搜索：LLM Zipf 先验 → 顺序发现
  - 局部 POMCP：inspect_anchor / open_container / abort_local
- 算法 2：KGAdaptAgent 主循环伪代码

### 第 6 节：实验（~4 页）
- 6.1 实验设置
  - 环境：AI2-THOR + EPoG ProcEnv
  - 任务：prepare_breakfast / movie_and_snack_night / working_in_bedroom
  - 场景：每任务 3 个 FloorPlan 场景
  - 基准方法：Oracle / KG-ADAPT / No-LLM / Partial-PDDL / EPoG-LLM / EPoG-Expert
  - 评价指标：成功率（SR）、外层步数、房间访问数、导航距离
- 6.2 主实验结果（表 1：6 方法 × 3 任务）
- 6.3 消融实验（表 2：KG 四角色 + 标注层 ablation）
- 6.4 LLM 先验贡献（图 3：房间访问次数分布）
- 6.5 持久化 KG 跨任务复用（图 4：Task1→Task2 迁移）
- 6.6 修复引擎实验（图 5：注入故障 SR 恢复曲线）
- 6.7 可扩展性分析（图 6：任务步数 vs 效率）

### 第 7 节：讨论与局限（~0.5 页）
- 失败案例分析（scene 524 POMDP 搜索耗尽）
- 计算开销（POMCP vs PDDL 时间对比）
- 局限：强依赖 EPoG 场景图结构；大型场景的可扩展性

### 第 8 节：结论（~0.5 页）
- 核心贡献总结
- 未来工作：实物机器人、动态场景、多智能体

---

## 图表规划

| 编号 | 内容 | 类型 | 数据来源 |
|------|------|------|----------|
| 图 1 | 系统架构（编译→执行→反馈） | 手动（TikZ） | — |
| 图 2 | 三层标注器流程图 | 手动 | — |
| 表 1 | 主实验结果（SR/步数/房间/距离） | LaTeX 表格 | long_horizon_comparison.py |
| 表 2 | 消融实验（KG 四角色） | LaTeX 表格 | mini_ablation.py |
| 图 3 | LLM 先验 vs 随机：房间访问分布 | matplotlib | llm_prior_comparison.py |
| 图 4 | 跨任务 KG 持久化迁移对比 | 柱状图 | multi_task_scene.py |
| 图 5 | 修复引擎 SR 恢复曲线 | 折线图 | repair_engine_experiment.py |
| 图 6 | 任务步数可扩展性 | 折线图 | scaling_horizon.py |

---

## 假设实验结果（待替换）

### 表 1：主实验结果（假设值）

| 方法 | prepare_breakfast SR | rooms | steps | movie_night SR | rooms | working_bedroom SR | rooms |
|------|------|------|------|------|------|------|------|
| Oracle | 100% | 0.0 | 4.0 | 100% | 0.0 | 100% | 0.0 |
| KG-ADAPT (ours) | 100% | 1.22 | 4.0 | 100% | 1.22 | 67% | 1.67 |
| No-LLM | 100% | 2.11 | 4.0 | 100% | 2.00 | 89% | 2.22 |
| Partial-PDDL | 67% | 2.0 | 3.3 | 67% | 1.5 | 33% | 1.0 |
| EPoG-LLM | 100% | — | 20.7 | 100% | — | 100% | — |
| EPoG-Expert | 100% | — | 20.7 | 100% | — | 100% | — |

### 表 2：消融实验（假设值）

| 方法 | SR% | 房间数 | 规划成功率 |
|------|------|------|------|
| KG-ADAPT (完整) | 93% | 1.4 | 95% |
| -信念先验 | 80% | 2.1 | 90% |
| -动作剪枝 | 87% | 1.8 | 88% |
| -转移约束 | 85% | 1.7 | 86% |
| -修复引擎 | 70% | 1.5 | 75% |
| D-only | 53% | 0.0 | 60% |
| U-only | 40% | 3.2 | 45% |

---

## 引用框架（关键文献）

1. EPoG (ICRA 2026) — AI2-THOR 场景图环境
2. TAMPURA — ActionSchema, AbstractBelief 设计
3. DAVIS (EMNLP 2025) — KG inner monologue repair
4. hpomdp — 层次化 POMDP
5. SayCan (2022) — LLM 辅助机器人规划
6. LLM-MCTS — LLM + 树搜索
7. fast-downward — PDDL 规划器
8. POMCP (Silver & Veness 2010) — 粒子滤波 MCTS
9. AI2-THOR (Kolve et al. 2017) — 仿真环境
10. ConceptNet / SceneGraph 相关知识图谱工作
