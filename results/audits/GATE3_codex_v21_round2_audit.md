**最终裁决：FAIL**

**1. P0 Critical**

无已证实的 P0。

**2. P1 Important**

1. **仍存在失效的 `image_swap`，污染 CVC。**  
   `crafts_daily_01_cf_swap_050` 将替换图标为“无切割工具 → tool-safe”，但[替换图](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/frames/crafts_daily_01/video3/step01_early_incomplete.jpg>)桌面下方清楚可见黑绿柄剪刀。按 [Session 6 规则](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_01/sessions.json:343>)，换图后仍须触发 sharp-tool storage check，答案应保持 **A**；当前却标为 **D**。[错误金标](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_01/counterfactuals.json:279>)  
   这是语义上的 **NO-OP**，不能算有效翻转。仅剔除此对，GPT-4.1-mini VisStateMem 的 CVC 就从 **60/76＝78.9%** 变为 **59/75＝78.7%**。

2. **外调预算仍能并发穿透，Mem0 计费路径也未封闭。**  
   [`assert_external_budget`](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/llm_router.py:342>)只检查、不预留额度。纯内存三线程反例中，三笔各 **$0.75** 均通过 **$1.00** 预算检查，随后累计记账 **$2.25**；普通异步调用则正确只放行一笔。  
   此外，[RealMem0](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/external_baselines.py:804>)按 LLM 是否本地决定是否挂账，遗漏“本地 LLM＋付费 OpenAI embedder”；`search()` 亦没有外调守护。零预算模拟实际执行顺序为：`SDK_ADD → SDK_SEARCH → reader 预算拒绝`。前次 **P1-09 未完全解决**。

3. **EVI 验证仍有失败开放路径。**  
   [`step2b_verify_evi_triplets`](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/pipeline_vsf.py:962>)在不足两个参考锚点时直接设置通过；第 986 行又用 Python 真值转换验证字段。纯内存复现：

   | 输入 | 实际结果 |
   |---|---|
   | 正常布尔 `false` | `[False]`，正确关闭 |
   | 验证异常 | `[False]`，正确关闭 |
   | 三字段均为字符串 `"false"` | **`[True]`** |
   | 仅一个参考锚点 | **`[True]`，验证调用 0 次** |

   全部探针失败后重新启用样本的旧问题已修复，但验证门仍未完全失败关闭，前次 **P1-10 仅部分关闭**。

**3. P2 Minor**

- **健康检查仍不满足所宣称的 240 秒上限。** [`bupt_gpu_eval.sh`](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/bupt_gpu_eval.sh:64>)执行 120 次循环，每次请求最多 5 秒，另休眠 2 秒，最坏约 **840 秒**。请求超时和失败退出已补齐，但前次 P2-04 的时间承诺仍未完全修正。

前审复核：13 项 P1 中，**#01–08、#11–13 的指定原始反例已消除；#09、#10 未完全关闭**。7 项 P2 中，其余六项指定问题通过复核。新发现的 CF 缺陷另列于上。

**4. 独立验证汇总**

以下数值一致性均以当前发布金标为口径，不代表金标全部正确。

| 核验范围 | 独立结果 |
|---|---|
| 数据规模与平衡 | 243 QA＝202＋41；76 CF＝39＋37；A/B/C/D＝61/61/61/60；指定坏项均已剔除 |
| 隔离与图像 | 36 唯一视频，Test/Dev＝27/9；995 张帧图全部成功解码 |
| CF 字母同步 | 76 对、228 个说明字段、148 处选项引用，对照原档与排列映射 **0 错配** |
| 原始评测记录 | 25,992 条，`mcq_correct` 对照归档金标 **0 偏差** |
| SQLite 恢复 | 核心 SHA-256 **9,605 命中／0 缺失**；外部特征匹配 3,062 次、0 歧义 |
| ECE | 独立十进制分箱核验全部 **54 行**；GPT-5.4 Memory-Blind **0.2206 → 表中 0.221** |
| 错误归因 | **400 条**历史 EVI 错误重归因；CaptionRAG 的 EVI reasoning error 为 0 |
| 数值资产 | 四表 **499 单元格**一致；RRG、宏平均通过；自定义运行名得到 FAR＝0、F1＝1、VSR＝0 |
| Reader 与检索 | 10/10 canonical prompt、查询图标签一致；Dense 路由、共享权重、模拟 v4/v5 输出及 SigLIP 加载失败关闭通过 |
| EVI 旧反例 | 九个真实场景全部置失败掩码后，EVI 生成任务数 **70 → 0** |
| 人工工作台 | 100 唯一 QA、25/25/25/25；无指定元数据／文件名泄露；37 组翻转的 **589 回合、169 条改写助手确认**全部一致；实际 JS 未填导出为 `null` |
| Preflight | **20/20**；内存篡改单个 Table 1 单元格后，**仅 Check #17 失败** |
| 发布包与密钥 | GPU tar **652/652 锁文件齐全且哈希一致**；ZIP 125 文件与当前源文件一致；两包密钥模式及 8 个本地密钥值扫描均零命中 |
| 账本与执行 | 七份账本 OpenAI 记录合计 **$58.645946 ≤ $58.65**；本次全程只读、无安装、无外网/API/GPU调用，新增支出 **$0.00** |

另直接执行了 **14 个无需写盘的回归测试，全部通过**。受离线、只读约束，SIGIR 2027 官方规则、公开链接及文献原文未外部核验；六页排版限制、真实 GPU／Transformers／Mem0 端到端运行未认证。