# Reproducibility & Verification Guide (CausalVisMem v2.1)

This guide documents exact offline verification (`$0.00` API cost), open-weight GPU reproduction (`$0.00` API cost), human validation scoring, and paper asset regeneration for **SIGIR 2027 Resources Track**.

---

## 1. Environment Setup

- **Python**: 3.11–3.13 (tested on Windows Python 3.13.5 and Linux Python 3.12 on RTX 4090 D)
- **Node.js** *(optional, recommended)*: v18+ (enables end-to-end DOM & tamper-rejection tests in `tests/test_human_validation.py`)
- **Core dependencies** (CPU-only offline verification):
  ```bash
  pip install -r requirements.txt
  ```
- **Additional GPU dependencies** (only needed to re-run open-weight VLMs + multimodal dense retrieval on local GPUs):
  ```bash
  pip install -U vllm sentence-transformers transformers timm mem0ai qdrant-client
  ```

---

## 2. Offline Zero-Cost Verification (`$0.00`, Pure CPU)

All verification commands below run 100% offline with zero network or paid API calls (`CUDA_VISIBLE_DEVICES=""` supported):

### 2.1 Unit & Regression Test Suite
```bash
pytest tests/ -q
```
Covers:
- `tests/test_core.py`: schema invariants, leak gates, integer-binned ECE, parser edge cases.
- `tests/test_end_to_end_mock.py`: streaming memory lifecycle, `VisStateMem v3` modules, budget locks, mock harness.
- `tests/test_external_baselines.py`: `DenseVisStateMemAgent` EVI routing & No-Hint slot preservation, grammatical `mask_explicit_session_hints`, semantic `abstention_choices` FAR, canonical prompt parity across all 10 readers, pure-CPU BM25 IR diagnostics parity, and exhaustive cell-by-cell reconciliation across all 5 LaTeX tables.
- `tests/test_human_validation.py`: opaque-ID (`QA-001`..`QA-100`, `CF-001`..`CF-044`) & fresh CSPRNG option permutation, Node DOM two-stage execution + post-reveal tamper rejection, fail-closed scorer checks, order-invariant distinct-pool IAA, and zero-leak Chinese companion verification.

### 2.2 Deterministic 20-Check Preflight & Full-Closure SHA-256 Lock Audit
```bash
python scripts/preflight_audit.py --no-write
```
Verifies all 20 hard assertions (read-only, zero disk mutations):
- 36/36 unique upstream YouCook2/COIN `video_id`s & strict 27/9 Test/Dev frame SHA-256 isolation (#01–#03).
- Evidence session integrity, EVI-CF 30/30 unseen query isolation & exact 15/15 verdict balance, DVU ordering, zero CF NO-OPs/stale letters/dropped flip clauses (#04–#07).
- Exact `159 QA / 44 CF` release hygiene (`0` S11 `video2` frames, `0` `snake_case` leaks, `0` `FRAME_1` placeholders, `0` duplicates, `A/B/C/D = 40/40/40/39`, fixed-cycle baseline `28.9%`) (#08–#11).
- Exact integer-binned ECE, parser, grammatical No-Hint masking, `DenseVisStateMem` routing, and 10/10 reader prompt parity (#12–#14).
- GPU launcher static hygiene, opaque-ID zero-gold workbenches & synced ZH manuals (#15–#16).
- Exhaustive cell-by-cell & raw-record numeric reconciliation of `table1..5.tex` & `ir_behavior_diagnostics_v21.json` vs. `master_metrics_v21.json` and raw `records.jsonl` (#17), SQLite ECE recovery + 8,511-row per-record ledger `sqlite_ece_recovery_ledger.jsonl` (#18), SIGIR 2027 LaTeX source & compiled `tex_build_receipt_v21.json` 6-page compliance (#19), and full-closure SHA-256 + raw-records manifest `results/preregistration_v21.json` (#20). Note: during active blind validation `.gitignore` excludes `coordinator_key_*_v21.json` from public Git tracking; audit & full release packs include them so default `--no-write` verifies the entire lock (`--gpu-bundle-mode` is available when verifying stripped BUPT GPU nodes omitting frozen cloud records).

### 2.3 Deterministically Re-Curating `data/release_v21/` from `data/release/`
```bash
python scripts/curate_v21_release.py
```
Uses atomic inherited-ACL staging with automatic backup restoration on failure; reproduces all 9 Test scenarios (`159 QA / 44 CF`) byte-identically from the archived `data/release/`.

### 2.4 Recomputing All Paper Tables, Figures, IR/Behavior Diagnostics & Statistical Tests
```bash
python scripts/analyze_ir_and_behavior.py
python scripts/recompute_v21_assets.py
```
Reads archived cloud `results/frozen_test_*/records.jsonl`, open-weight GPU `results/frozen_test_v21_*/records.jsonl`, unified-`v2.1` bridge runs `results/v21_bridge_*/`, and read-only SQLite caches when present — or **automatically falls back to the published fail-closed per-record ledger `results/paper_assets_v21/sqlite_ece_recovery_ledger.jsonl`** when SQLite caches are omitted (e.g., clean unpack of `dist/causalvismem_claude_audit_pack.zip`) — to regenerate:
- `results/paper_assets_v21/ir_behavior_diagnostics_v21.json`
- `results/paper_assets_v21/master_metrics_v21.json`
- `results/paper_assets_v21/robustness_stats_v21.json`
- `results/paper_assets_v21/sqlite_ece_recovery.json` & `sqlite_ece_recovery_ledger.jsonl`
- `results/paper_assets_v21/table1_main_results.tex` .. `table5_v21_bridge.tex`
- `results/paper_assets_v21/fig1_*.{pdf,png}` .. `fig7_*.{pdf,png}`

---

## 3. Open-Weight GPU Reproduction (`$0.00` API Cost)

Hardware used in our reported open-weight experiments: **1x NVIDIA RTX 4090 D (24 GB VRAM)**, 16 vCPU, 60 GB RAM, CUDA 12.x, `vLLM`.

### 3.1 One-Click Open-Weight Evaluation
```bash
# Backbone #1: Qwen3-VL-8B-Instruct (Core 5 archs x 4 arms + CFs + BGE-M3/SigLIP2 + No-Hint + Fair-Mem0 + official mem0ai)
bash scripts/bupt_gpu_eval.sh Qwen/Qwen3-VL-8B-Instruct 8000 1

# Backbone #2: InternVL3-8B (2nd open-weight VLM family; 24 GB VRAM notes below)
bash scripts/bupt_gpu_eval.sh OpenGVLab/InternVL3-8B 8000 0
```

### 3.2 Practical 24 GB VRAM Tuning Notes (Verified on RTX 4090 D)
- **`Qwen3-VL-8B-Instruct`**: `--dtype bfloat16 --gpu-memory-utilization 0.96 --max-model-len 18432 --max-num-seqs 2 --limit-mm-per-prompt '{"image": 24}' --enable-prefix-caching`. Run the dense retriever client (`BGE-M3` + `SigLIP2`) on CPU (`CUDA_VISIBLE_DEVICES=""`) so vLLM retains 100% of GPU VRAM.
- **`InternVL3-8B`**: Requires `--chat-template-content-format string --max-model-len 32768 --hf-overrides '{"max_dynamic_patch":3}'` on vLLM so 20-image `FullContext` requests fit cleanly within 32K context and 24 GB VRAM without triggering video-processor kwarg errors.
- **Official `mem0ai` SDK (`mem0ai_official`)**: Uses local Qdrant + local `bge-m3` embeddings + local vLLM (`Qwen3-VL-8B-Instruct`) at `$0.00` API cost. On NFS home directories, set `HOME`, `MEM0_DIR`, `TMPDIR`, and working directory to local `/tmp` with `MEM0_TELEMETRY=False` to avoid NFS stale-file-handle errors during Qdrant cleanup. Note: auditing our 317-record diagnostic run observed empty `full`-arm retrievals (`0` retrieved sessions) on 7/9 scenarios under local `Qwen3-VL-8B-Instruct`, so `recompute_v21_assets.py` logs its per-scenario diagnostic in `master_metrics_v21.json["mem0ai_sdk_diagnostic"]` while excluding it from Table 1 to prevent a strawman comparison.
- **Re-aggregation**: Copy `results/frozen_test_v21_*` back to the repo and run `python scripts/recompute_v21_assets.py`.

---

## 4. Two-Stage Human Validation Protocol & Scoring

1. **Export fresh blinded assignments** (generates fresh per-item OS CSPRNG option permutations, opaque `IMG-01` image slot IDs, and separate coordinator keys; note `.gitignore` excludes `coordinator_key_*_v21.json` during active blinding, whereas full release/audit archives include them for `preflight_audit.py --no-write` full-closure verification):
   ```bash
   python scripts/human_validation.py export --release-dir data/release_v21 --out-dir results/human_validation_v21 --n 100 --seed 42
   python scripts/human_validation.py export-cf --release-dir data/release_v21 --out-dir results/human_validation_v21 --seed 42
   python scripts/build_zh_companions.py
   ```
2. **Stage 1 (Annotators)**: Distribute ONLY `human_validation_*_v21.html` and `companion_zh_*_v21.html`. Collect and retain each annotator's `*_stage1_blind.json` **before** releasing Stage 2.
3. **Stage 2 (Post-Blind Gold Audit)**: Distribute `human_validation_*_v21_stage2_audit.html`; annotators import their retained Stage-1 blind JSON, complete quality criteria, and export `*_ratings.json`.
4. **Fail-Closed IAA Scoring (with mandatory Stage-1 cross-check)**:
   ```bash
   python scripts/human_validation.py score-combined \
     --qa ann1_100qa_ratings.json ann2_100qa_ratings.json \
     --cf ann1_cf_ratings.json ann2_cf_ratings.json \
     --qa-stage1 ann1_100qa_stage1_blind.json ann2_100qa_stage1_blind.json \
     --cf-stage1 ann1_cf_stage1_blind.json ann2_cf_stage1_blind.json
   ```

---

## 5. Building the Overleaf LaTeX Package

Compile `paper/main.tex` with `pdflatex` + `bibtex` (standard `acmart` `sigconf,natbib=true,review` class; all referenced tables and vector PDFs live in `results/paper_assets_v21/`). A self-contained Overleaf ZIP is packaged in `dist/causalvismem_sigir2027_overleaf.zip`.
