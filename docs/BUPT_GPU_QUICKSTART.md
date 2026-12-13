# BUPT「人人有算力」开源 VLM & 多模态稠密检索一键部署指南 (`CausalVisMem v2.1`)

本包 (`dist/causalvismem_bupt_gpu_pack.tar.gz`，**不含任何 `.env` 或 API 密钥**，内置自校验 `EXECUTION_BUNDLE_MANIFEST.json`) 包含全闭包 SHA-256 锁定版 **CausalVisMem v2.1 Frozen Test + Dev**（9 Test 场景 **159 纯净知识去重唯一验证问答 / 44 对唯一反事实干预（14 逐图验证换图 + 30 句子级手术式翻转，EVI-CF 严格 15 认可 / 15 驳回）**、修复后 Session-11 历史会话、独立打乱均衡的 A/B/C/D 选项 + 3 Dev 场景 126 验证问答与全部真实关键帧，干净解包即可 20/20 通过 `preflight_audit.py --no-write --gpu-bundle-mode`）以及 100% 开源评测脚手架（已统一全部 10 类架构 `CANONICAL_READER_SYSTEM_PROMPT`，并加固了 `mktemp` 私有配置、端口占用预检、PID 存活与 `/v1/models` 服务模型核验）。

## 推荐算力配置
- **单卡 RTX 4090 / 4090 D (24GB)** 或 **A100 (40GB / 80GB)**，CUDA 12.x，PyTorch 2.4+，磁盘空闲 ≥ 40 GB（用于缓存 HuggingFace 权重）。
- 详见根目录 [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) 中的 24 GB 显存实测参数（`Qwen3-VL-8B-Instruct` `--max-model-len 18432 --max-num-seqs 2`、`InternVL3-8B` `--chat-template-content-format string --hf-overrides '{"max_dynamic_patch":3}'` 及官方 `mem0ai` 本地 `/tmp` 规避 NFS 锁）。

## 四步极速跑完开源双家族 + BGE-M3 + SigLIP2 + 官方 `mem0ai`（¥0 API 成本）

### 第 1 步：上传并解压
把 `dist/causalvismem_bupt_gpu_pack.tar.gz` 上传到算力平台（如 `/root/autodl-tmp/` 或个人目录），执行：
```bash
tar -xzf causalvismem_bupt_gpu_pack.tar.gz
cd procvismem
```

### 第 2 步：安装依赖（约 2 分钟）
```bash
pip install -r requirements.txt
pip install -U vllm sentence-transformers transformers timm mem0ai qdrant-client
```
> 建议先运行 `pytest tests/ -q` 与 `python scripts/preflight_audit.py --no-write --gpu-bundle-mode` 确认环境与包体 20/20 全绿。

### 第 3 步：一键运行开源 VLM 全量 9 场景 `v2.1` 评测
1. **主力开源家族 #1：`Qwen3-VL-8B-Instruct`（5 核心架构 × 5 诊断臂 + BGE-M3 + SigLIP2 + No-Hint 压力测试 + Fair LLM-Mem0 + 官方 `mem0ai`）**：
   ```bash
   export HF_ENDPOINT=https://hf-mirror.com
   bash scripts/bupt_gpu_eval.sh Qwen/Qwen3-VL-8B-Instruct 8000 1
   ```
2. **主力开源家族 #2：`InternVL3-8B`（跨开源视觉编码器家族验证）**：
   ```bash
   bash scripts/bupt_gpu_eval.sh OpenGVLab/InternVL3-8B 8000 0
   ```
   *(若需自定义端口如 `8001`，直接修改第二个参数即可；脚本会自动拒绝已占用端口、使用 `mktemp` + `chmod 600` 临时配置、先验证新启动 PID 存活再核对 `/v1/models` 确认为目标模型后才开始评测。)*

### 第 4 步：回收结果文件
评测结束后，将 `procvismem/results/frozen_test_v21_*` 打包下载回本地 `research/procvismem/results/`：
```bash
tar -czf bupt_gpu_v21_results.tar.gz results/frozen_test_v21_*
```
下载回本地后运行 `python scripts/recompute_v21_assets.py`，所有开源 `v2.1` 模型结果将自动发现并合入论文主表（Table 1）、稠密检索表（Table 4）和全部矢量图！
