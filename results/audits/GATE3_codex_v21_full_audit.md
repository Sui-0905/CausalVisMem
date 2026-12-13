**最终裁决：FAIL。**

全程只读，未修改文件、未安装依赖、未调用网络或收费 API；本次审查 API 花费 **$0.00**。现有 preflight 确实返回 **20/20 PASS**，但独立重算和反例测试发现以下阻塞性缺陷。

以下路径均位于项目根目录 `C:\Users\21782\OneDrive\Desktop\Y1_summer vacation\research\procvismem`。

**P0 Critical**

未发现已证实的 P0。

**P1 Important**

1. **ECE 分箱存在实际数值错误，影响论文核心结果。**  
   [src/eval_harness.py:86](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/eval_harness.py:86>)：`np.linspace` 生成的边界包含 `0.6000000000000001`，导致置信度 **0.4、0.6 被合并进同一箱**。

   可复现：`compute_ece([0.4, 0.6], [True, False])` 返回 **0.0**；按代码声明的五个等宽区间，正确结果为 **0.6**。

   使用 SQLite 恢复的置信度，按精确十进制边界重算，54 组中 **6 组 ECE 改变**，包括：

   | 系统／臂 | 当前资产 | 独立重算 |
   |---|---:|---:|
   | GPT-5.4-mini Caption-Only | 0.2678 | 0.288980 |
   | GPT-5.4-mini RawPixel | 0.1176 | 0.120816 |
   | GPT-5.4 Fair Mem0-Text | 0.0939 | 0.102041 |
   | GPT-5.4 Caption-Only | 0.0841 | 0.087347 |
   | GPT-5.4 Memory-Blind | **0.2033** | **0.213061** |

   因而论文、教授汇报及 `sqlite_ece_recovery.json` 中的 **0.203** 需要修正。

2. **至少三个 `image_swap` CF 的金标无效。**

   | CF | 可复核证据 |
   |---|---|
   | `crafts_daily_03_cf_swap_053` | `sessions.json:726` 规定“**至少三件**→multi-piece；一或两件→minimal”。替换图和 rationale 明确只有 **stem＋bucket 两件**，却标为 A：multi-piece；应对应 B：minimal。见 [counterfactuals.json:274](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_03/counterfactuals.json:274>)。 |
   | `crafts_daily_03_cf_swap_015` | 题干问“工作台后方高台上一排容器”。替换图后排仍清楚有 **五个以上**；金标却转向右侧另一组四个容器 C，改变了被计数对象。见 [counterfactuals.json:226](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_03/counterfactuals.json:226>)。 |
   | `culinary_01_cf_swap_044` | Session 2 明确规定不锈钢→standard heat。替换图是反光不锈钢碗，CF 却标为“dark metal→low-medium heat cap”；四选项还缺少“不锈钢＋standard heat”的正确组合。见 [counterfactuals.json:355](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/culinary_01/counterfactuals.json:355>)。 |

   这些问题会改变 CVC。仅重新判定前两条，GPT-4.1-mini VisStateMem 的配对正确数就从 **62/79 变为 60/79**；这尚未处理第三条。

3. **已知规则边界缺陷仍残留于三道 ESB 题。**  
   [crafts_daily_02/qa_verified.json:485](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_02/qa_verified.json:485>) 的 `esb_033` 和第 529 行的 `esb_034`，仍将抹茶饮品归入“paper or inorganic crafts”分支；其中金标甚至称其为 **“inorganic beverage preparation”**。这与 `curate_v21_release.py:33` 删除 `esb_048` 的既定理由同类。

   [repair_assembly_02/qa_verified.json:353](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/repair_assembly_02/qa_verified.json:353>) 的 `esb_033`，把塑料外壳归入限定为“rigid wood or metal parts **only**”的分支。现有规则不能唯一推出这些金标。

4. **“0 残留旧字母”不成立。**  
   独立对照归档与 `choice_permutations`，发现 **26 条 `swap_rationale`** 残留旧字母；另有 **10 对 CF 的 17 个金标说明字段**未同步重排。

   例如 `crafts_daily_03_cf_swap_014` 当前标签为 **C→B**，但 [counterfactuals.json:223](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_03/counterfactuals.json:223>) 仍解释为 **A→D**。

   根因在 `curate_v21_release.py:191–200`：只处理 `(A -> B)` 和部分 `Choice/Option` 写法，遗漏 `(A)`、`matching A`、`from B to A`、金标前缀等形式。

5. **100-QA 工作台在 Stage 1 直接泄露弃权方向。**  
   [scripts/human_validation.py:287](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/human_validation.py:287>) 将 `subtask` 放在始终可见的元信息中。实际网页第 **228 行**显示：

   `Task: CMC-ABS (visual_unanswerable_abstention)`

   抽样中的 **13 道弃权题**因此在盲答前可识别。金标还以 `data-gold*` 属性及隐藏正文随 HTML 下发；不能宣称“完全隐藏金标”。

6. **CF 人工工作台与模型评测构造了不同的反馈翻转世界。**  
   [scripts/human_validation.py:558](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/human_validation.py:558>) 仅列出上传轮替换，并说明其他内容不变；模型端 `memory_agents.py:55–88` 还会改写后续确认轮。

   实证：工作台第 **3 对** `crafts_daily_03_cf_flip_081` 将 Session 13 上传评价改为 APPROVED，却保留助手的 **“flagged … rejected … do-not-use”**。人类 CF 有效性和 CVC 因此不能直接验证模型实际接受的刺激。

7. **修复后的错误归因没有进入重算资产。**  
   [scripts/recompute_v21_assets.py:443](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/recompute_v21_assets.py:443>) 直接统计历史 `failure_stage`，没有调用修正后的归因函数。

   按当前函数重算，发现 **400 条**应从 `experiential_reasoning_error` 改为 `delivery_drop`：五模型分别为 **105、140、66、42、47 条**。例如 GPT-4.1-mini CaptionRAG 有 **13 条**此类错误，已经污染 `master_metrics_v21.json` 和图 5。当前归因函数本身通过了零历史图反例测试。

8. **新数据版本由运行名猜测，支持的自定义运行名会静默算错。**  
   [scripts/recompute_v21_assets.py:462](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/recompute_v21_assets.py:462>)、第 562 行通过 `run_id` 是否含 `v21` 选择字母映射。

   对同一组 **全部预测正确**的均衡 v2.1 记录，仅改变名称：

   | `run_id` | FAR | Sel-Abs F1 | VSR |
   |---|---:|---:|---:|
   | `custom_balanced_run` | **8.33%** | **0.2941** | **29.11%** |
   | `frozen_test_v21_custom_balanced_run` | 0 | 1 | 0 |

   官方 BUPT 命名路径正常，自定义 `--run-id` 路径仍有隐患。

9. **预算“硬断路器”可被并发绕过，部分调用未纳入账本。**  
   [src/llm_router.py:435](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/llm_router.py:435>) 在发请求前检查余额，却不预留额度，也不在实际发送前重新检查。纯内存模拟中，预算 **$1.00** 接受三笔各 **$0.75** 的并发调用，累计 **$2.25**。

   此外，`external_baselines.py:163` 的 embedding 调用和第 757 行的官方 Mem0 写入绕过 router 计费。因此账本总额不能证明实际全部 OpenAI 消耗完整入账。

10. **EVI 质量验证全部失败时，会重新启用全部失败样本。**  
    [src/pipeline_vsf.py:1289](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/pipeline_vsf.py:1289>)：`evi_slots` 为空时无条件重新加入所有 probe。

    将真实场景的 `verified_query_mask` 全部在内存中置为 False，仍生成 **12 道 EVI 任务**。质量门不是失败即停止。

11. **GPU 包不满足其携带的完整锁。**  
    [scripts/pack_bupt_bundle.py:97](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/pack_bupt_bundle.py:97>) 只打包 Test，不包含 Dev。

    实际 tar 包缺少锁清单中的 **161 文件：24 个 Dev JSON＋137 张 Dev 帧**。`preflight_audit.py:172` 又无条件遍历 `data/release_dev`，干净解包后会先因目录不存在报错，无法复现本地的 20/20。

12. **preflight 的数值检查可以漏过严重表格篡错。**  
    [scripts/preflight_audit.py:573](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:573>) 仅在整张表中搜索少数数字字符串，没有逐行逐列对齐。

    在内存中把 Table 1 GPT-4.1-mini RawPixel 的 **90.2 改成 0.0**，20 项检查仍全部 PASS。Check 16 同样未检查可见的弃权元信息；Check 7 未检查前述 26 条非箭头字母残留。

13. **“全部 ECE 为 100% SHA-256 恢复”的声明超出了实际覆盖。**  
    [scripts/recompute_v21_assets.py:318](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/recompute_v21_assets.py:318>) 对外部基线采用 token 特征匹配，而非精确请求哈希。

    我复现得到 **9,685 次精确命中、0 次缺失**；但另有 **2,971 条 token-signature 匹配＋459 条保留旧值**。`paper/main.tex:113` 与教授汇报第 16 行将其概括为“全部 ECE 100% 精确 SHA 恢复”不准确。

**P2 Minor**

1. **长句解析仍未彻底修复。**  
   [src/leak_gates.py:176](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/leak_gates.py:176>)：  
   `A careful review suggests option C is best.\nConfidence: 4`  
   实际返回 **`("A", 0.8)`**，把冠词 A 当成答案。`Confidence: .85` 也未被解析。裸 `1→0.20`、所测 Markdown 粗体格式已通过。

2. **仍有二次舍入误差。**  
   `recompute_v21_assets.py:714–730` 先舍入百分比再相减，造成：
   - GPT-4.1-mini FullContext：RRG₂ **22.85→22.86**，RRG₁ **47.75→47.76**。
   - RawPixel：RRG₁ **43.26→43.27**。
   - GPT-5.4 Fair Mem0-Text 五任务宏平均：**0.785434→0.785433**。
   - ECE 先舍入四位再显示三位，还使 Table 1 两个未受分箱错误影响的单元格出现 **0.175→0.176、0.086→0.087** 的差异。

3. **场景 p 值上界被向下舍入。**  
   `paper/main.tex:127、141` 写 `p≤0.0078`，但对应精确值为 **0.0078125**。作为严格上界应写 `≤0.0079` 或直接给出精确值。

4. **健康检查不是严格 240 秒超时。**  
   `bupt_gpu_eval.sh:64` 的 `curl` 没有连接／请求超时；单次请求阻塞时，循环次数不能提供总时间上界。动态端口配置和正常未就绪退出分支已经存在。

5. **部分旧辅助脚本仍保留已知错误统计口径。**  
   `src/reporting.py:78、227` 对场景 CVC 做未加权平均；`scripts/red_team_gate2.py:44` 仍按全部审计项计算 CF 有效率。当前 v2.1 主资产没有使用这些口径，但重新调用会产生误导结果。

6. **nugget 清洗会截断单词。**  
   `curate_v21_release.py:58` 使用 `short[:80]`。实际 `crafts_daily_03_ver_015` 的 nugget 以 **`behind th`** 结尾，不是完整原子事实。

7. **论文存在模型版本引文错配。**  
   `paper/main.tex:170` 为 Qwen3-VL 引用 `bai2025qwen25vl`；该 BibTeX 条目明确是 **Qwen2.5-VL Technical Report**。

**已独立验证无误的核心部分**

| 检查项 | 结果 |
|---|---|
| 发布规模与 ID | **245 唯一 QA＝204 可回答＋41 弃权；79 唯一 CF＝42 swap＋37 flip** |
| 总体选项分布 | **A/B/C/D＝62/61/61/61**；五任务内部均满足最大差≤1 |
| 上游隔离 | metadata 与 manifest 一致；**36 唯一 video_id，Test/Dev＝27/9，无交叉** |
| 图像完整性 | **995 JPG＋12 PNG** 全部成功解码；引用图无缺失 |
| EVI／DVU 结构 | 37 个独立未见查询帧未进入历史；DVU 证据时序、swap 目标会话一致 |
| Loftus | **9/9** 确有未被洗白的具体错误口头断言 |
| 当前锁 | **652/652 SHA-256 一致**，缺失／额外／变更均为 0 |
| 原始评测记录 | **25,992 条** `mcq_correct` 全部符合归档金标 |
| 主要统计 | 在现有金标下，**1,217 项独立计数／统计比较零偏差**；视觉、像素、投递增益的 McNemar 上界成立 |
| D 选项准确率 | 五模型分别 **23、23、25、22、24 /26**，支持报告的 **84.6%–96.2%** |
| 四张 LaTeX 表 | 与当前生成逻辑逐字一致；上述 ECE 错误和舍入问题仍会随生成逻辑保留 |
| Reader prompt | 10 类 reader 的正常／Oracle 路径使用相同 canonical system prompt；Memory-Blind 有显式独立提示 |
| Dense 路由 | 离线 spy 确认 EVI、No-Hint 调用 `(score, sid)` 的 `retrieve_scored`，默认 K=4 保留 top-2；日期、Day N、`thean` 回归通过 |
| GPU 静态配置 | BGE-M3 Qdrant **1024 维**配置、headless OpenCV、SigLIP2 默认失败即报错均存在 |
| 人工网页局部功能 | 100 题 **25/25/25/25**；79 CF；原始阶段文件名扫描零命中；DVU 换图标注目标 Session；实际 JS 未填导出为 `null`，评分器排除缺失值 |
| 打包密钥检查 | ZIP **125** 项、tar **495** 项；未检出本地实际密钥或实值 `sk-…` 密钥 |
| 账本 | 7 份 ledger 的 OpenAI 记录合计 **$58.645946＜$58.65**；账本覆盖缺口见 P1-09 |

未运行会写盘的完整 pytest／生成脚本。已执行 10 个不需文件写入的回归测试及 preflight 函数。当前环境缺少真实 Transformers／Mem0 依赖及 TeX 编译器，因此 **HF v5、官方 Mem0、GPU 端到端运行和正文六页限制未获实测认证**；SIGIR 2027 官方规范、截止日期、公开链接及三篇近邻文献的原文内容，依照禁止联网要求未作外部核证。