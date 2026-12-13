# Datasheet for CausalVisMem v2.1

Following *Datasheets for Datasets* (Gebru et al., CACM 2021) for **SIGIR 2027 Resources Track**.

---

## 1. Motivation

### 1.1 For what purpose was the dataset created?
**CausalVisMem v2.1** was created to provide a transparent, leak-screened, version-locked test collection and paired counterfactual diagnostic harness for **long-horizon multimodal personal agent memory**. Prior conversational memory benchmarks (LoCoMo, LongMemEval, MemoryAgentBench) are primarily text-centric, whereas passive video QA benchmarks (Visual Haystacks, EgoSchema, Video-MME) lack interactive multi-session histories, evolving personal rules, and user feedback updates. Recent multimodal memory studies (MemEye, MemLens, DeliverMem) documented write-time caption loss and delivery bottlenecks; CausalVisMem complements them with:
1. **Dual-mode paired counterfactuals**: same-video real-frame `image_swap` pairs (dialogue held identical) and polarity-resolved `feedback_flip` pairs over unseen query frames (holding visual history, personal rules, DVU retirements, Loftus recollections, and non-polarity turns intact).
2. **Cognitive diagnostic decomposition**: five distinct tasks (`VER`, `ESB`, `DVU`, `EVI-CF`, `CMC-ABS`), five diagnostic ablation arms (`memory_blind`, `text_blind`, `caption_only`, `full`, `oracle`), open-ended free-recall recognition–recall gap (`RRG`), integer-binned metamemory calibration (`ECE`), and a `No-Session-Hint` retrieval stress test.
3. **Forensic resource governance**: full-closure SHA-256 locking (`results/preregistration_v21.json`), a 20-check automated validator (`scripts/preflight_audit.py`), and opaque-ID, freshly-permuted, two-stage human validation workbenches (`scripts/human_validation.py`).

### 1.2 Who created the dataset and on behalf of which entity?
Created by **Haolin Sui** at Beijing University of Posts and Telecommunications (BUPT), Beijing, China, for academic research.

### 1.3 Who funded the creation of the dataset?
Academic research conducted at BUPT. Historical `v2.0` cloud evaluation records were collected under a bounded personal academic API budget; `v2.1` curation, open-weight GPU evaluation (`Qwen3-VL-8B-Instruct`, `InternVL3-8B`, `BGE-M3`, `SigLIP2`, `mem0ai` on BUPT student GPU compute `gpuhub.bupt.edu.cn` RTX 4090 D), and the free-tier `gemini-3.5-flash-lite` unified-`v2.1` bridge incurred `$0.00` paid API cost, while the supplementary `gpt-4.1-mini` unified-`v2.1` calibration + dual-judge open-RRG bridge recorded `$2.9520` nominal API spend across `3,796` OpenAI bridge ledger entries (`data/cache/v21_bridge_openai_ledger.jsonl`).

---

## 2. Composition

### 2.1 What do the instances represent?
Each **scenario** represents a synthetic 20-session longitudinal interaction between a user and a multimodal personal assistant spanning three real physical tasks (3 distinct instructional videos per scenario, interleaved across Early Sessions 1–6, Mid Sessions 7–13, and Late Sessions 14–20). Each session contains dialogue turns and optional attached real step-boundary keyframes.

Each **QA instance** (`qa_verified.json`) consists of:
- A natural-language question grounded in one or more historical visual sessions (plus an unseen held-out query frame for `EVI-CF`).
- Four multiple-choice options (`A`–`D`), explicit semantic `abstention_choices` flags, a canonical gold letter, a free-recall gold answer, and word-boundary `atomic_nuggets`.
- Gate audit metadata (`gate_audit`) recording leak-gate execution and honest skipped-gate serialization (`gate2_rotations=0`, `gate2_passed=null`, `gate4_prior_passed=null`, `gate3_caption_bypass_passed=false`) on unanswerable visual abstention items.

Each **counterfactual pair** (`counterfactuals.json`) pairs a retained QA item with either:
- `image_swap`: replacing one historical frame with a distinct real frame from the same instructional video while holding all dialogue text identical; or
- `feedback_flip`: holding all historical photos and the unseen `EVI-CF` query photo identical while flipping historical user approval/rejection polarity via `turn_overrides` and `_resolve_session_turns()` (rewriting verdict/rework sentences and dependent cross-session references while preserving all personal rules, DVU retirements, Loftus recollections, and non-polarity turns across all 600 resolved sessions).

### 2.2 How many instances are there in total?
- **Frozen Test (`data/release_v21/`)**:
  - **9 scenarios**, **27 unique upstream instructional videos** (YouCook2 + COIN), **180 dialogue sessions**.
  - **159 unique verified QA items**:
    - `VER` (Visual Episodic Recall): **64**
    - `CMC-ABS` (Cross-Modal Conflict & Visual Abstention): **34** (**31** visual abstention + **3** verified Loftus verbal misinformation items)
    - `EVI-CF` (Experiential Visual Induction): **30** (30 unique unseen query frames across 30 unique reference-session pairs; exact **15 Approved / 15 Flagged** verdict balance)
    - `DVU` (Dynamic Visual-State Updating): **22**
    - `ESB` (Episodic–Semantic Rule Binding): **9**
    - Answerable vs. Unanswerable split: **128 answerable** (**80/128 = 62.5%** flagged caption-resistant under Gate 3 brief-caption screening) + **31 visual abstention**.
    - Option balance (independently shuffled per-task target multisets, `curate_v21_release.py`): **`A=40, B=40, C=40, D=39`** (max single-letter baseline **25.16%**; per-task `max-min <= 1`; fixed-cycle ID-order baseline **28.9%**).
  - **44 unique paired counterfactual interventions**:
    - **30** `feedback_flip` pairs (100% of `EVI-CF`, exact 15/15 polarity flips).
    - **14** photo-verified `image_swap` pairs (longest-choice baseline **6/14 = 42.9%**; 0 NO-OPs, 0 mirror transitions).
- **Physically Disjoint Dev Split (`data/release_dev/`)**:
  - **3 scenarios**, **9 unique upstream instructional videos**, **126 verified QA** across **71** unique session/query frames (`60` session context + `11` query-only; **137** caption-inclusive asset closure).
  - **Zero overlap** with Frozen Test across upstream `video_id`s (27 vs. 9 = 36/36 unique), `question_id`s, `pair_id`s, and frame SHA-256 hashes.
- **Historical `v2.0` Archive (`data/release/`)**:
  - Retained unmodified (`355 QA`, `89 CFs`) strictly for provenance auditing and offline cryptographic SHA-256 SQLite ECE replay.

### 2.3 What data does each split contain, and are there confidentiality or PII issues?
- **Visual frames**: Step-boundary RGB JPEG keyframes extracted from public academic instructional videos (YouCook2 culinary recipes and COIN procedural tasks). No private user photos, medical records, or personally identifiable private communications are included.
- **Dialogue logs**: Controlled synthetic transcripts authored via the Visual-State-First (VSF) pipeline; contain zero real user PII.
- **Human validation coordinator keys**: `results/human_validation_v21/coordinator_key_*_v21.json` store the mapping between opaque blind IDs (`QA-001`..`QA-100`, `CF-001`..`CF-044`), per-item option permutations, and canonical keys. These files are excluded from annotator distribution (and git-ignored in public releases during active annotation) so annotators cannot recover gold labels from public scripts.

### 2.4 Are there any known errors, sources of noise, or redundancies?
We explicitly disclose remaining structural properties verified during multi-round forensic audits:
1. **Shared visual scenes across distinct questions**: While `100-QA` and `44-CF` human validation packs are strictly disjoint at the `question_id` level (`144/159 = 90.6%`), distinct questions can draw from shared underlying sessions/videos; known cross-question answer-leaking items were pruned in Rounds 1–2 (`DROP_R1_AUDIT_QA_IDS`, `DROP_R2_AUDIT_QA_IDS`).
2. **Small Loftus verbal-misinformation stratum**: After rigorous pruning of scrubbed or contradictory distractors, only **3** verified Loftus items remain (`n=3`), and standard BM25/dense retrievers on `gpt-4.1-mini` miss the later misinformation session on 3/3 items (passing without encountering the verbal distractor).
3. **EVI-CF same-step visual similarity**: Unseen `EVI-CF` query frames come from held-out timestamps of the same procedural step as their matched historical reference frame; an elementary 64x64 pixel-L1 nearest-reference check over labeled upload turns (via the shared `v2.1` upload tagger) recovers **28/30 (93.3%)** original verdicts across both all-session and `ev_sessions`-scoped pools (missing `culinary_02_evicf_080` and `repair_assembly_01_evicf_075`), **30/30 (100.0%)** flipped verdicts unrestricted (**28/30 = 93.3%** `ev_sessions`-scoped), and **28/30 (93.3%)** paired MPFR (`results/paper_assets_v21/ir_behavior_diagnostics_v21.json`), separating same-step visual matching from cross-viewpoint procedural generalization.
4. **Archived `v2.0` cloud runs vs. unified `v2.1` calibration bridges & GPU runs**: Cloud proprietary model Table 1 cells (`gpt-4.1-mini`, `gpt-5.4-mini`, `gpt-5.4`, `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`) are exact integer-count re-aggregations of frozen `v2.0` records filtered to the final `159 QA / 44 CF` IDs (evaluated under archived `v2.0` option order, pre-repair histories, and legacy prompt formatting). To verify conclusions cleanly across protocol versions, `scripts/run_isolated_eval.py` also executes **unified `v2.1` calibration bridges** (`5,014` bridge records across `gpt-4.1-mini` core/ablations/dual-judge `v2.1`-nugget open RRG and free `$0.00/M` `gemini-3.5-flash-lite`, bringing total archived + bridge records to `37,853`) under canonical prompts, repaired S11 histories, and balanced A–D options (`results/paper_assets_v21/table5_v21_bridge.tex`). Open-weight GPU runs (`Qwen3-VL-8B-Instruct`, `InternVL3-8B`, `BGE-M3 + SigLIP2`, plus a 317-record unmodified `mem0ai` SDK diagnostic run excluded from Table 1 due to silent empty-store JSON extraction failures on 7/9 scenarios — see `master_metrics_v21.json["mem0ai_sdk_diagnostic"]`) likewise ran under unified `v2.1` prompts and balanced option order (`v21_243` superset deterministically filtered with 0-mismatch verification to `159 QA / 44 CF`). Note: archived `VisStateMem` `v2.1` evaluation caches retained `legacy_assistant_window_fallback=True` for one neutral session (`crafts_daily_02` S3) to maintain exact SHA-256 request-hash parity across the four evaluated backbones; the shared `classify_upload_feedback_tag()` helper defaults to user-only (`include_assistant_window=False`) and supports `legacy_assistant_window_fallback=False` directly.

---

## 3. Collection, Curation & Verification Process

### 3.1 How were the data collected and curated?
1. **Visual-State-First (VSF) Generation (`src/pipeline_vsf.py`)**: Extracted 36 disjoint videos from YouCook2 & COIN; partitioned visible frame facts into *public context*, *hidden visual facts* (`forbidden_terms`), and *occluded/absent aspects* **before** dialogue generation to prevent transcript leakage.
2. **Four-Gate Automated Screening (`src/leak_gates.py`)**: Filtered 934 raw candidates -> 376 gate survivors (40.3%) -> 355 archived `v2.0` items (38.0%).
3. **Deterministic Forensic Curation `v2.0 -> v2.1` (`scripts/curate_v21_release.py`)**:
   - Pruned **105** same-frame duplicate paraphrases.
   - Pruned **7** early visually/rule-flawed QAs and **9** broken/NO-OP CFs.
   - Pruned **19** Session-11 project-photo mismatch QAs and repaired all 9 `sessions.json` Session-11 `video2 -> video3` attachments.
   - Pruned **46** cross-task / same-video / same-rule / same-EVI-pair knowledge duplicates.
   - Pruned **13** Round-1 red-team QAs + **3** Round-1 broken/mirror CFs.
   - Pruned **6** Round-2 red-team QAs (cross-question answer leaks and contradictory ESB dialogues) + **6** Round-2 visual-mismatch / reverse-transition CFs.
   - Sanitized all **36** raw `snake_case` schema tokens and all **28** literal `FRAME_1` dialogue placeholders.
   - Applied independently shuffled per-task A/B/C/D balancing (`A=40, B=40, C=40, D=39`), length-balanced verbose `image_swap` options, and single-pass choice-letter rewriting.
   - Final count: `355 - 105 - 7 - 19 - 46 - 13 - 6 = 159` unique QA; `44` unique CFs (`14 image_swap + 30 feedback_flip`).

### 3.2 How is human validation conducted?
We ship an **opaque-ID, freshly-permuted, tamper-locked two-stage bilingual (ZH/EN) validation suite** (`scripts/human_validation.py`, `scripts/build_zh_companions.py`):
- **Stage 1 (Blind HTML + Zero-Leak Blind Pack + Synced ZH Companion)**: `QA-001`..`QA-100` (100 Non-CF QA) and `CF-001`..`CF-044` (all 44 CFs) = **144/159 (90.6%)** coverage with zero canonical IDs, zero semantic frame filenames (`IMG-01`.. opaque slot IDs), zero `_cmcabs_`/task labels, zero gold text/attributes, and fresh per-item OS CSPRNG option permutations (`secrets.SystemRandom()`). Annotators lock and submit `*_stage1_blind.json` before seeing gold labels.
- **Stage 2 (Coordinator-Held Audit HTML)**: Cryptographically bound via `assignment_sha256`; refuses post-reveal overwriting or unlocking of locked blind answers (case-insensitive annotator lock) and rejects external canonical IDs; collects 3 quality criteria (QA) or 4 criteria (CF).
- **Fail-Closed Scorer (`score`, `score-combined`)**: Mandates retained Stage-1 blind cross-checks by default (rejecting omitted locked Stage-1 items and partial-vote `approved` forgeries), recomputes `blind_correct`, `blind_paired_cvc`, and `approved` directly from locked blind choices + Coordinator Key + strict boolean votes, and omits order-dependent pooled two-column Cohen's $\kappa$ for distinct rater pools (reporting per-pool $\kappa$ and order-invariant pooled raw agreement & Gwet's AC1).

---

## 4. Distribution, Licensing & Maintenance

### 4.1 Licensing and Terms of Use
- **Code, harness, agents, and validation tooling**: **MIT License** (see [LICENSE](LICENSE)).
- **Derived annotations, dialogues, and curated JSONs**: **CC BY-NC 4.0** (Non-Commercial Academic Research).
- **Upstream video keyframes**: Derived strictly from **YouCook2** and **COIN** academic datasets; users must comply with the respective upstream non-commercial research licenses and YouTube terms of service.

### 4.2 Maintenance & Integrity Verification
- Every released file (code, secret-free configs, `data/release_v21/`, `data/release_dev/`, keyframes, tables, and workbenches) is SHA-256 locked in `results/preregistration_v21.json`.
- Integrity and zero-leak invariants are verified offline at `$0.00` cost via `pytest tests/ -q` and `python scripts/preflight_audit.py --no-write`.
- Maintainer: Haolin Sui (`haolinsui@bupt.edu.cn`), BUPT.
