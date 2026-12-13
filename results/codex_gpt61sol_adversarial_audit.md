**独立取证审计报告｜2026-11-30**

**当前裁决：Reject。主要问题是评测有效性、错误归因和过度主张；目前没有发现足以指控“伪造整套实验结果”的证据。**

我直接读取了指定源码、发布数据、全部冻结结果、预注册文件、四张表、统计 JSON、论文和教授汇报，并自行重算。以下区分**确定错误**、**设计混杂**和**尚未证明的风险**。全程只读，未调用实验模型、未修改文件。

---

**一、确实经得住核查的部分**

| 核查项目 | 独立结果 |
|---|---|
| 预注册代码 SHA-256 | **6/6 匹配** |
| Test 数据文件 SHA-256 | **36/36 匹配** |
| Test 规模 | **355 QA、180 sessions、89 CF：52 image swaps＋37 feedback flips** |
| Dev 规模 | **126 QA、60 sessions、27 CF** |
| 视频 ID 隔离 | Test 27、Dev 9，**无交集** |
| 发布数据引用图片 | Test 230 路径、Dev 71 路径，**无缺失** |
| Dev/Test 图片字节 SHA-256 | **无交集** |
| EVI query 图片直接出现在所属历史中 | **0 项** |
| 冻结原始结果 | **12 个 `records.jsonl`，共 25,992 条** |
| `mcq_correct` 对照实际金标重新计算 | **0 处不一致** |
| 单个运行内重复 `(system, arm, question_id)` | **0 项** |
| 合并后 summary 的样本数、准确率、分任务准确率、token、图片数 | **与原始记录一致** |
| robustness 的 Answerable-Only、LOSO 范围 | **与原始记录一致** |

检查本地 API ledger，未发现冻结时间之前、标签指向 Test 场景的 `eval_` 调用。这支持当前冻结顺序，但本地日志不是不可篡改的第三方证明。

**重要边界：SHA 匹配只证明当前文件与清单一致，不证明数据正确、没有捷径、基线公平或统计推断成立。**

---

**二、数据与反事实：存在真实问题，四道 Gate 没有提供论文宣称的保证**

**1．86 道弃权题根本没有执行完整四道 Gate。**

[src/leak_gates.py:379–402](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/leak_gates.py:379>) 对 `is_unanswerable` 直接跳过三个检查，写入：

```python
gate2_blind_hits=0
gate2_passed=True
gate3_caption_hits=0
gate3_caption_bypass_passed=True
gate4_prior_hits=0
gate4_prior_passed=True
```

这些 `0` 是**未执行检查的占位值**，不能作为实测零命中。

因此：

- `paper/main.tex:28,95` 的“每题通过四道 Gate”不成立。
- “233/355＝65.6% strictly caption-proof”包含 **86 道自动通过的弃权题**。
- 真正执行检查的可回答题中，caption-proof 标记为 **147/269＝54.65%**；且通过标准仍允许 **2/4 次答对**。
- Gate 3 的 caption 检查本来就没有纳入最终 `overall_passed`，见 `leak_gates.py:466–480`。

应改为“按具体模型和阈值筛查”，不能叫“严格字幕不可破解”。

**2．答案位置严重失衡，存在确定的无图捷径。**

实际 Test 金标：

| 位置 | 数量 |
|---|---:|
| A | 122 |
| B | 151 |
| C | 52 |
| D | 30 |

**永远选择 B 即得 151/355＝42.54%。** ESB 中 **42/54＝77.78%** 的答案为 A；CMC-ABS 没有任何 A 金标。

按任务分别取多数答案的位置，事后诊断可达 **212/355＝59.72%**。这不是独立训练的基线成绩，但足以证明位置结构有问题。

Gate 中轮转选项，并没有使最终发布选项平衡。论文不能从若干 Memory-Blind 模型表现差，推导出“没有捷径”。

**3．实际图片抽检：有有效样本，也有错误和歧义。**

- **有效样本：`crafts_daily_01_ver_005`。** 原图确实显示浅色低帮鞋；金标 B 有视觉依据。发布的对话不能直接给出鞋的颜色和类型。不过，同一场景将地面播种视频描述为“阳台容器种植”，体现了对话与照片的自然性问题。

- **确定有问题：`repair_assembly_02_esb_030` 及其 CF。**  
  [QA:532](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release/repair_assembly_02/qa_verified.json:532>)、[CF:217](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release/repair_assembly_02/counterfactuals.json:217>)。  
  Session 6 的规则针对 **rubber、foam、black gasket/tire**；选项却擅自替换为“黄色擦拭垫”。CF 金标 D 声称“只有刚性木/金属部件”，实际替换图里仍有蓝色手套，桌边也有黄色垫。规则适用范围与选项描述均不可靠。不能把 A→D 当作已验证的严格翻转。

- **确定有问题：`crafts_daily_03_dvu_063` 的 CF。**  
  [QA:942](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release/crafts_daily_03/qa_verified.json:942>)、[CF:298](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release/crafts_daily_03/counterfactuals.json:298>)。  
  问题问“哪个容器装着**已准备好的绿茶**”；替换图展示向白碗倒透明热水，CF 答案说明却改成“接收泡茶热水的容器”。**问题语义没有保持有效，金标换了判据。**

- **应标歧义：`crafts_daily_02_esb_048`。**  
  [QA:534](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release/crafts_daily_02/qa_verified.json:534>) 将抹茶饮料称为“inorganic craft item”。原规则只区分叶/茎/花瓣与纸/无机工艺品，没有明确覆盖饮料。原审计认定必须选 botanical，同样过强：正确处理是**规则覆盖不足，需要重写或排除**。

- **EVI 的“未见帧”不等于强泛化。**  
  `crafts_daily_01_evicf_075` 的 query 与参考帧视觉上近乎相同，但并非字节或像素完全相同。将图片统一缩至 160×90 后，37 个 EVI query 中，9 个与最近参考图的平均绝对 RGB 差不超过 5/255。该阈值只是近重复诊断，不能证明作弊；它说明当前任务很大程度是**同视频近邻原型匹配**，不宜直接包装成复杂阈值学习。

**4．反事实没有完整独立复验，流水线还有失败放行路径。**

在 `src/pipeline_vsf.py`：

- **969–986**：EVI 验证器先被告知预期匹配答案，存在确认偏差。
- **987–988**：验证异常直接 `ok = True`。
- **1289–1292**：没有有效 EVI slot 时，重新加入全部候选。
- **1704–1705**：CF 作者可修改原题选项，却不强制同步原题 gold/nuggets。
- **1774–1820**：Gate 审查原题；保留 CF 主要依据原题存活，**没有对每个干预后的完整输入重新独立过 Gate**。

后三项中部分是潜在缺陷；不能无证据断言都影响了当前发布集。但上述坏 CF 已证明，现有筛选不足以保证全部翻转有效。

---

**三、源码与基线公平性**

**1．主检索成绩大量依赖显式地址提示。**

**355/355 道 Test 题均含 `Session ` 提示。**

[src/memory_agents.py:145–170](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/memory_agents.py:145>) 给匹配 Session 的 BM25 分数直接 **+10**；`external_baselines.py:219–242` 给 Dense 分数 **+5**。VisStateMem 还在 `memory_agents.py:825–868` 优先硬选这些 Session。

这不属于偷读金标，但很多题是在**按地址取记录**。97% 左右的标准检索表现不能直接说明解决了困难的视觉记忆搜索。

**2．最严重的 Dense 解释错误：EVI 路径绕过了 Dense/SigLIP。**

[src/memory_agents.py:779–839](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/memory_agents.py:779>) 在 EVI 题上优先按显式 Session 或反馈标签选择锚点。

[src/external_baselines.py:343–349](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/external_baselines.py:343>) 的 No-Hint 分支同样如此：

```python
evi_units = self._select_contrastive_evi_units(route_q)
# 非空时直接使用，不调用 dense_retriever.retrieve
```

独立逐项对照 BM25-VSM 与标准 Dense-VSM：

- 37 道 EVI 原题：**37/37 检索会话相同、输入 token 数相同、送图数相同**。
- 37 道 feedback-flip：同样全部一致。
- 原题有一项预测变化，翻转题有一项预测变化。

因此，`paper/main.tex:175`、汇报第 46 行将 MPFR **33/37→35/37** 归因于升级 Dense，没有实现依据。该变化来自相同 EVI 路由条件下的重复模型输出，不能归功于 Dense。

**即使现在装上 SigLIP2，该 EVI 分支也可能继续绕过它。GPU 补跑前必须先修路由。**

**3．No-Hint 结果不能证明“文本嵌入不可替代视觉索引”。**

问题有三层：

- Dense 文档含 `caption_map`，见 `external_baselines.py:190–194`，不能笼统称为“无字幕索引”。
- No-Hint 删除了原先高权重的地址捷径，同时改变 VSM 路由。
- EVI 失败路径甚至没有实际使用 Dense 排序。

另外，表中的 `R@k` 实现是：

```python
ev.issubset(retrieved_sessions)
```

见 `scripts/build_paper_assets.py:121–131`。这是**全部证据会话命中率**，不是通常的逐相关项 Recall@k；VSM 路由后的结果也不是纯 Dense retriever 的召回率。

**4．VisStateMem 获得了针对生成模板定制的规则与提示。**

- `memory_agents.py:649–675`：更新、偏好、失败、规则的手写正则。
- `pipeline_vsf.py:873–907`：数据生成器植入几乎同样的反馈和更新措辞。
- `memory_agents.py:968–974`：四条针对任务的系统指令。
- `external_baselines.py:637`：Mem0 reader 仅用泛化的“根据记忆和照片准确回答”。

FullContext/RawPixel 的提示也包含任务指导，不能说它们完全没有；但当前比较仍混合了**检索、标签、上下文长度和提示工程**。内部消融不能替代“所有架构使用同一 reader prompt”的对照。

**5．Mem0 有真实 LLM 调用，但不是官方 Mem0 实验。**

`external_baselines.py:545–585` 确实执行写入整合，这是有效修复。

但当前主表使用的是自制 Mem0-style：

- 全部 20 个 Session 的 bullets/captions 都进入 ledger，`593–600`。
- consolidation 接收文本与 captions，不接收原始照片，`547–567`。
- 官方库代理是另一个类，`664–769`；主表没有它。

可以称“LLM-consolidated episodic-memory baseline”；**“100% 公平的真实 Mem0”应删除。**

**6．视觉消融没有控制当前 query 图像。**

`memory_agents.py:233–239`：

- `text_blind` 的 EVI 输入没有当前 query 图；
- `caption_only` 和 `memory_blind` 却有当前 query 图。

Gate 2、caption Gate 的 EVI 调用又没有传当前 query 图，见 `leak_gates.py:407,446`。

所以“去掉视觉历史”的差值还混入了**去掉当前视觉输入**；过滤与最终评测的条件也不一致。

**7．生命周期“归因”基本是错误分类启发式。**

`eval_harness.py:63–77`：

- 没送图且答错→`delivery_drop`；
- DVU 答错→`stale_update_error`；
- EVI 答错→`experiential_reasoning_error`；
- CMC 非弃权答错→`misinformation_sycophancy`；
- 最后两个分支都返回 `visual_encoding_loss`。

**即使提供 Oracle 结果，也没有真正区分剩余机制。** 选择了错误答案不等于接受了植入的误导答案。汇报第 18 行据此宣称“定位根因”，属于循环解释。

**8．“冻结”没有覆盖实际执行闭包。**

预注册没有锁住：

- `external_baselines.py`、`pipeline_vsf.py`、`llm_router.py`；
- 实际 provider/role 配置；
- 图片字节、Dev 数据；
- 外部运行脚本和统计生成代码。

`external_baselines.py:3–4` 甚至明确以“放在锁外保持原 hash”为设计理由。**旧 hash 没变，不代表整个实验协议没变。**

---

**四、数值核验：主计数是真的，但有严重统计与表述问题**

**1．原始成绩可重现。**

下表全部使用原始正确数量，避免二次舍入：

| 模型 | FullContext Acc → VSM Acc | FullContext CVC → VSM CVC |
|---|---|---|
| GPT-4.1-mini | 307/355 → 311/355 | 52/89 → 69/89 |
| GPT-5.4-mini | 291/355 → 309/355 | 46/89 → 58/89 |
| GPT-5.4 | 335/355 → 335/355 | 70/89 → 75/89 |
| Gemini-3.1-lite | 290/318 → 297/318 | 56/81 → 63/81 |
| Gemini-3.5-lite | 324/355 → 328/355 | **73/89 → 68/89** |

“所有模型准确率持平或更高”在点估计上成立；“全面占优”不成立。GPT-4.1-mini 上 RawPixel **320/355**、Mem0-Pixels **315/355** 都高于 VSM **311/355**。

**2．视觉增益的 p 值不是编造的。**

自行按配对错误不一致项重算 exact McNemar：

| 模型 | Full vs Text-Blind | Full vs Caption-Only |
|---|---:|---:|
| GPT-4.1-mini | 5.7934×10⁻³⁴ | 4.3487×10⁻⁶ |
| GPT-5.4-mini | 2.0750×10⁻³⁰ | 5.3449×10⁻⁶ |
| GPT-5.4 | 2.2177×10⁻³⁹ | 3.6014×10⁻⁸ |
| Gemini-3.1-lite | 7.0704×10⁻³⁹ | 1.7951×10⁻¹⁰ |
| Gemini-3.5-lite | 1.9725×10⁻³⁹ | 5.9005×10⁻¹⁵ |

因此论文的两个 p 值上界可以重现。**但对应干预混杂仍在，而且题目共享视频、规则和历史，不满足简单独立样本的理想条件。**

**3．ECE 有确定解析错误，必须重算。**

[src/leak_gates.py:203–209](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/leak_gates.py:203>)：

```python
if 0.0 <= val <= 1.0:
    conf = val
elif 1.0 < val <= 5.0:
    conf = val / 5.0
```

提示要求 `Confidence: <1-5>`，但输出 **1 被记为 100%，2 却记为 40%**。

我重建 Memory-Blind 请求指纹，读取实际缓存回答，只修正裸输出 `Confidence: 1`：

| 模型 | 修正条数 | 当前 ECE → 仅修正此 bug 后 |
|---|---:|---:|
| GPT-5.4-mini | 94 | **0.404507 → 0.283944** |
| GPT-5.4 | 278 | **0.624789 → 0.225915** |

这不是小数点问题。表 1 的 ECE 和相关“元记忆”解释目前不可信。

**4．“90% 反事实有效”用了错误分母。**

实际 `red_team_gate1_frozen_test.json`：

- 抽检 30 题；
- **只有 11 题有 CF**；
- 其中 **8 题 `cf_flip_valid=true`**。

因此原日志对应的是 **8/11＝72.73%**，不是 27/30＝90%。另外 19 个无 CF 项被当成成功或不适用未排除。

`autoresearch_runner.py:259–261` 对缺失字段默认 `True`，加剧了这个问题。

更糟的是，`193–197` 按数组位置给证据图标 Session：ESB 第一张图常属于视觉 Session，却会被标成前面的**规则 Session**。这会污染旧红队判断。

**5．发现 9 处表 1 二次舍入误差。**

| 表 1 行号、字段 | 当前 → 从原始计数直接舍入 |
|---|---|
| 10，GPT-4.1 Memory-Blind Overall | 37.8 → **37.7** |
| 13，GPT-4.1 Mem0-Text EVI | 51.3 → **51.4** |
| 13，同项 CMC-ABS | 77.5 → **77.6** |
| 26，GPT-5.4-mini CaptionRAG EVI | 51.3 → **51.4** |
| 27，GPT-5.4-mini Mem0-Pixels Overall | 82.2 → **82.3** |
| 29，GPT-5.4-mini RawPixel DVU | 84.9 → **84.8** |
| 31，同模型 Oracle DVU | 84.9 → **84.8** |
| 49，Gemini-3.1 FullContext CMC | 94.2 → **94.3** |
| 55，Gemini-3.5 Caption-Only DVU | 65.1 → **65.2** |

原因是先把比例舍入为四位小数，再转百分比。它们不是大规模造假证据，但应统一从整数计数格式化。

**6．其他需要更正的数字或解释。**

- **token 节省范围错误：**五模型实际为 **78.2378%–79.6278%**，应写 **78.2%–79.6%**，不是 78.5%–79.6%。
- **通过率分母混淆：**376/934＝40.26% 是所有 Gate 存活候选比例；最终发布是 **355/934＝38.01%**。汇报第 14 行将最终 355 题与 40.3% 混写。
- **表 1 图注的 89 CF 不适用于 Gemini-3.1：**该模型实际 **81 CF**。
- **LOSO 只是删去一个场景后的汇总敏感度，不是跨场景泛化实验。**半范围小，不代表未见场景性能稳定。
- **CVC 与总体 Acc 分母不同，且 CVC 要两次都正确。**不能把二者差值全部解释为“反事实脆弱性”；应补 CF 子集原题准确率。
- **J1/J2 并没有不同的 strict/semantic rubric。**`eval_harness.py:297–303` 两者使用同一个 `eval_open_judge`；`prompts.yaml:220–230` 都要求全部 nuggets。当前只能称“两模型、同 rubric”，不能把模型宽严差异写成预先设计的两种评分制度。
- **温度 0 的声明不完全真实：**`llm_router.py:443–450` 对 GPT-5 路径没有发送 temperature。
- **缓存指纹漏掉 `max_tokens` 等请求参数，**见 `llm_router.py:342–348`；旧截断结果有复用风险。当前 ledger 也不保存 `finish_reason`。

在统计稳健性方面，我额外做了以场景为整体翻转的双侧配对敏感度检验：GPT-5.4-mini 的 CVC 比较从逐题 McNemar **p＝0.022656**，变为场景整体符号翻转 **p＝0.078125**。这不是唯一正确检验，但明确说明其显著性依赖分析单位；不能只报最有利的逐题结果。

---

**五、旧 GPT-5.4 审计：哪些有效，哪些遗漏或夸大**

它正确指出了提示不对称、正则路由、Session 捷径、Oracle 命名和失败分类的问题。这些值得保留。

但它不是完整独立取证：

- `scripts/full_adversarial_audit_gpt54.py:31–36` 的源码输入**没有 `pipeline_vsf.py`**。
- 它没有直接读取发布样本、图片、原始 `records.jsonl`。
- 两次输出各限 **3200 tokens**；报告在两部分都明显截断。
- 因而“Full”“Unfiltered”描述了部分输入长度，不能证明审计完整性。

它漏掉了本次最重要的问题：**confidence=1、弃权题 Gate 占位通过、233/355 的构成、CF 分母、答案位置失衡、Dense EVI 绕行、J1/J2 同 rubric、实际温度、token 范围、红队图片 Session 错标。**

它也有过度指控：

- 将标准 harness 已正确 reset/rebuild 的 Dense CF 路径仍描述为高危路由错误，缺乏实际反例。
- 将 Oracle 接收 gold sessions 视为“critical”，忽略当前论文已经明确其不是严格上界。
- 说视觉增益 p 值缺证据，准确说法应是**它没有检查到支撑来源**；本次原始重算可以重现。
- 旧 LOSO、表 4 图注、Oracle 名称等批评针对旧文本；当前部分已经修复，不能重复当作现存错误。

它给“borderline / weak accept at best”的判断过于乐观：没有检查核心原始材料，就不足以给出这种成熟度判断。

---

**六、SIGIR 2027 Resources Track 真实评估**

官方要求是：**正文最多 6 页、单匿名、必须署名、提供可工作的资源访问链接及使用条款**。当前汇报的“9–10 页”和 `paper/main.tex:1,22` 的匿名设置不符合要求；论文正文也没有资源访问链接。[SIGIR 2027 Resources Track 官方 CFP](https://sigir2027.org/pages/submit-resource.html)

资源创新性还面临直接近邻：**MemEye 已研究视觉记忆、字幕捷径及验证 Gate；DeliverMem 已研究固定检索后的像素投递优势；MemLens 已覆盖多会话多模态记忆与更新。**当前 Related Work 没有充分对照这些工作，不能把“保留原图＋视觉必要性检查”当作充分的新颖性依据。[MemEye](https://arxiv.org/abs/2605.15128)、[DeliverMem](https://arxiv.org/abs/2609.32590)、[MemLens](https://arxiv.org/abs/2605.14906)

以下为 **1–5 分**，不是录用概率：

| 维度 | 今天 | 只补 VLM＋SigLIP2＋100 题验证 |
|---|---:|---:|
| Novelty | 2 | 2 |
| Technical Rigor | 2 | 2–3 |
| IR Relevance | 3 | 3–4 |
| Reproducibility | 3 | 4 |
| Clarity | 3 | 3 |

**今天：Reject。**

**仅补三项实验：仍不能自动越过录用线。**如果继续使用现有绕行代码和显示金标的工作台，只是增加实验量。

**修复下列 P0、真正独立验证、重新冻结并补实验后：有机会达到 Borderline / Weak Accept。**最可信贡献应落在经过验证的资源、干预设计和可复现评测，而不是 VisStateMem 的全面优势。

---

**七、P0 / P1 / P2 行动清单**

**P0：投稿前必须完成，否则不应声称结果已就绪。**

1. **修复评测实现。**统一 1–5 confidence 解析；重算所有 ECE；缓存键纳入完整参数；记录 finish reason、实际请求参数、实际模型与失败情况。
2. **修复 Dense-VSM EVI 路由。**确保标准和 No-Hint 条件确实调用指定检索器；记录最终候选、排序分数、锚点和提示指纹。修完才跑 SigLIP2。
3. **重审全部 89 个 CF。**独立判断完整原始/干预世界，允许“不确定/无有效选项”；优先处理上述坏例。不得按新结果好坏删题。
4. **修正 Gate 语义。**未运行字段写 `null/not_run`；失败不能放行；分别报告可回答题和弃权题；匹配 Gate 与正式评测的 query-image 条件。
5. **进行真正独立的双人验证。**当前工作台在 `human_validation.py:135,159` 高亮并显示 gold。应先让标注者独立作答，再展示待审答案；隐藏预期 CF 翻转。100 题分层抽样，另对全部 89 CF 做专项审核，分别报告分母、分歧和裁决。
6. **平衡最终选项。**加入 always-A/B/C/D、问题/选项无图基线；公开变更映射，全部系统共同重跑。
7. **重新冻结完整版本。**锁图片、Dev/Test、router、外部基线、运行脚本、角色映射和统计代码；旧 Test 明确标为已检查数据，另建后续确认集，不能悄悄覆盖旧记录。
8. **修订论文及教授汇报。**删除“彻底证明无捷径”“100% 公平”“根因已定位”“全面帕累托占优”；修正本文列出的分母、舍入、token 范围及 J1/J2 描述。
9. **完成资源可用性。**署名、压至 6 页，加入可访问链接、数据来源与再分发条款。公开视频不等于自动获得再分发权；当前根目录没有 LICENSE。

**P1：使结论有说服力。**

- 所有架构使用相同 reader prompt；增加“RawPixel＋同提示/同标签”对照。
- 增加官方 Mem0 和直接相关的多模态方法；明确实现版本及预算。
- 增加详细、等预算 caption 基线。当前 captioner 被明确要求只写 1–2 句、避免穷举细节，不能据此宣布文字压缩普遍不可行。
- 在 Dev 固定 BGE/SigLIP 权重；区分纯检索指标与路由后指标。
- 采用场景/视频层统计、预先指定主比较、多重比较控制；对重复请求记录波动。
- 重命名失败“归因”为规则式错误标签，或用额外干预验证机制。
- 完整比较 MemEye、MemLens、DeliverMem，明确本资源新增了什么。

**P2：提高长期资源价值。**

- 增加真正自然的多会话数据，修正照片与叙事不一致。
- 加入跨视频、跨视角偏好迁移，控制近重复。
- 扩充只有 12 题的 misinformation 子任务。
- 提供最小离线复现、逐项计数与统计生成入口、版本变更记录和长期维护方案。

**最需要改变的不是模型规模，而是把“代码跑出了差异”与“资源有效、比较公平、机制得到证明”严格分开。当前前者有扎实记录，后三者尚未闭环。**