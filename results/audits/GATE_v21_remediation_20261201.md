# Dual-Gate / Triple-Gate Full-Repository Adversarial Audit Receipt — CausalVisMem v2.1 Remediation

- **Milestone**: Full-Repository `v2.0 -> v2.1` Forensic Remediation, Hardening, Re-Aggregation, Bilingual Blind-First Validation Workbenches, Manuscript/Report Sync, and BUPT GPU / Claude Audit Bundle Release
- **Date**: 2026-12-01
- **Workspace**: `c:\Users\21782\OneDrive\Desktop\Y1_summer vacation\research\procvismem`
- **API Cost Policy**: Strictly **`$0.00`** new paid API spend (all paid endpoints frozen; cumulative OpenAI spend verified at **`$58.645946 <= $58.65`** across all 7 `data/cache/*ledger*.jsonl` files)
- **Final Combined Verdict**: **`TRIPLE-GATE PASS` (`0 P0 Critical`, `0 P1 Important` across Gate 1, Gate 2, and Gate 3)**

---

## 1. Final Gate Verdicts

| Gate | Auditor / Verification Engine | Mode | Verdict | P0 | P1 | P2 (Non-Blocking) | Evidence Artifact |
| :--- | :--- | :--- | :---: | :-: | :-: | :-: | :--- |
| **Gate 1** | `scripts/preflight_audit.py` + `pytest tests/ -q` + Clean Tarball Extraction | Deterministic local CPU | **PASS** | 0 | 0 | 0 | `results/preflight_audit_report.txt` (`20/20 ALL GREEN`, `582/582` table cells, `29/29` pytest, `652/652` SHA-256 lock, unpacked tar `20/20`) |
| **Gate 2** | Independent Fresh Read-Only Subagent (`research`, Round 4 full-repo + Round 5 sign-off `a367bd03-d0b2-41c8-982e-6108d855e06f`) | Strictly read-only, `$0.00` | **PASS** | 0 | 0 | 2 | Full-repo independent raw recomputation (`582/582` cells, `9,605/9,605` SHA-256, `2,262` external DB, `100qa + 74cf` workbenches, tamper tests, concurrent async+sync budget stress test) |
| **Gate 3** | Local `codex exec -m gpt-6.1-sol -s read-only --ephemeral` (Round 4 sign-off after full-repo Rounds 1–3) | Strictly read-only, `$0.00` API | **PASS** | 0 | 0 | 1 | `results/audits/GATE3_codex_v21_round4_audit.md` (all `83/83` bold VisStateMem cells individually tamper-tested, `582/582` cells, `652/652` lock, `125/125` zip, `0` secret hits across 8 real local keys) |

---

## 2. Iterative Audit-Fix-Reverify Convergence Log (Full Repository)

1. **Gate 2 Round 1 (`de3ae242-53b9-44c8-9388-74204df266ed`)** -> `FAIL` (5 P0, 9 P1): fixed upstream video_id checks, real `known_bad_cf_qids`, Loftus verification, `DenseVisStateMemAgent` `(score, sid)` tuple routing & No-Hint slot retention, canonical reader prompt unification across all 10 architectures, zero-filename-leak bilingual workbenches, and `exact_sha256_missed == 0`.
2. **Gate 2 Round 2 (`13b15c94-d1cd-42cb-8279-8018db2be5a0`) & Gate 3 Round 1 (`GATE3_codex_v21_full_audit.md`)** -> `FAIL` (0 P0, 7 + 13 P1):
   - Fixed IEEE-754 `np.linspace` ECE binning bug (`0.6000000000000001` merging `0.4` & `0.6`) -> exact integer bin index `min(n_bins-1, floor(round(c, 8) * n_bins))` + raw float Table 1 formatting (`gpt-5.4` Memory-Blind ECE = `0.2206 -> 0.221`).
   - Removed 3 remaining rule-boundary ESB QAs (`crafts_daily_02_esb_033/034`, `repair_assembly_02_esb_033`) and 3 visually flawed `image_swap` CFs (`crafts_daily_03_cf_swap_053/015`, `culinary_01_cf_swap_044`).
   - Replaced multi-pass choice-letter regex with single-pass alternation regex across `swap_rationale`, `original_gold_answer`, and `counterfactual_gold_answer` (eliminating all 26 stale rationales + 17 stale gold answers + 0 double-permutations).
   - Fixed word-boundary atomic nugget truncation (`0` mid-word cuts), dynamic `attribute_failure_stage` re-attribution (`400` historical text-only EVI errors re-labeled `delivery_drop`, `CaptionRAG` EVI reasoning errors = `0`), data-inferred choice order on arbitrary custom `--run-id`, zero double-rounding (`RRG`, `macro_5task`, 3-decimal ECE), isolated `external_eval_cache.sqlite` `{0.2, 1.0}` recovery (`0` ambiguity), Stage-1 `subtask` hiding in 100-QA workbench, `_resolve_session_turns()` 1:1 flipped dialogue sync in CF workbench, full Dev+Test BUPT tarball bundling (`20/20` preflight out of the box), `p <= 0.0079` upper bound, `Qwen-VL` citation pairing, and deletion of obsolete `paper/refs.bib`.
3. **Gate 2 Round 3 (`64d76a43-8d26-4705-a46b-d49f38e567d8`) & Gate 3 Round 2 (`GATE3_codex_v21_round2_audit.md`)** -> `FAIL` (0 P0, 2 + 3 P1):
   - Visually verified and removed `crafts_daily_01_cf_swap_050` (Codex catch) and `crafts_daily_01_cf_swap_032` (bonus visual catch on the same `step01_early_incomplete.jpg` frame) -> exact **`243` unique QA (`202` answerable + `41` unanswerable, `61/61/61/60`)** and **`74` unique CFs (exact 50/50: `37 image_swap + 37 feedback_flip`)**.
   - Unified async & sync budget/ledger locking on a single `threading.Lock` (`_budget_lock`), fixed `_reserved_usd` leak on `_get_pool_and_sem()` failure, added atomic `external_budget_reservation` context manager for OpenAI embeddings and `RealMem0LibraryAgent` (`add()` & `search()` for paid LLM or paid embedder), and shared `_embed_cache` on `shared_from`.
   - Made `step2b_verify_evi_triplets` fail-closed on `< 2` anchors and strict Python boolean `val is True` (rejecting string `"false"`).
   - Fixed `scripts/red_team_gate2.py` to filter against actual `data/release/*/counterfactuals.json` CF-bearing items (`8/11 = 0.727`).
   - Hardened `parse_choice_letter` (`"Option A is wrong, so the answer is B." -> "B"`), separated `token_sig_matched_external_db (2,262)` vs `token_sig_matched_retired_fallback (800)`, explicitly documented left-closed 5-bin ECE convention, and added 240s wall-clock deadline to `scripts/bupt_gpu_eval.sh`.
4. **Gate 2 Round 4 (`a6c81afd-eaa0-44c6-a001-287a84cc1642`) -> `PASS` (0 P0, 0 P1)**; **Gate 3 Round 3 (`GATE3_codex_v21_round3_audit.md`)** -> `FAIL` (0 P0, 1 P1):
   - Caught `_parse_tex_table_sections` in `scripts/preflight_audit.py` skipping rows beginning with `\textbf{` (all 9 bold `VisStateMem` rows = 83 cells across Tables 1–3; all 582/582 cells themselves had 0 discrepancies).
   - Fixed `_parse_tex_table_sections` so Check #17 reconciles **all `582/582` cells** (`>= 580` assertion + regression test tampering a `\textbf{VisStateMem v3 (Ours)}` row), tightened Check #16 to `resolved_flips == 74`, clamped remaining-seconds curl timeouts in `bupt_gpu_eval.sh`, aligned `paper/main.tex:154` to unrounded `23.9pp`, applied strict `is True` to Stage-1 `visual_clarity_ok` and Stage-4 `valid_swap`, and removed unused `self._lock`.
5. **Gate 2 Round 5 (`a367bd03-d0b2-41c8-982e-6108d855e06f`) -> `PASS` (0 P0, 0 P1)** AND **Gate 3 Round 4 (`GATE3_codex_v21_round4_audit.md`) -> `PASS` (0 P0, 0 P1)**.

---

## 3. Non-Blocking P2 Notes Logged for Future Hygiene
- `scripts/bupt_gpu_eval.sh:66`: optional guard `if [ "${REM}" -le 0 ]; then break; fi` immediately after `REM=$((DEADLINE - SECONDS))` to close the sub-second second-boundary TOCTOU before `curl`.
- `src/pipeline_vsf.py:1136`: optional `is True` on Stage-3 `share_image` (gated by `fslot in slot_to_rel`; only affects future dataset regeneration, not frozen `v2.1`).

---

## 4. Verified Final Release State (`CausalVisMem v2.1`)
- **Dataset (`data/release_v21/`)**: `243` unique QA (`202` answerable [`119/202 = 58.9%` caption-proof] + `41` visual abstention; `VER=99, ESB=32, DVU=25, EVI-CF=37, CMC-ABS=50 [9 Loftus + 41 abstention]`; choice balance `A=61, B=61, C=61, D=60`, max `25.10%`, per-task `max-min <= 1`) and `74` unique paired CFs (`37 image_swap + 37 feedback_flip`, `0` NO-OPs, `0` stale letters). Disjoint Dev split (`data/release_dev/`): `9` unique videos, `126` verified QA, `137` referenced frames.
- **Full-Closure Lock (`results/preregistration_v21.json`)**: `652/652` files verified (`0` missing, `0` extra, `0` changed).
- **Publication Assets (`results/paper_assets_v21/`)**: `582/582` LaTeX table cells reconciled with `0` discrepancies; `9,605/9,605` SHA-256 core ECE hits (`0` misses) + `2,262` isolated `external_eval_cache.sqlite` matches (`0` ambiguity) + `800` retired archive fallbacks; `340` `Confidence: 1 -> 0.20` corrections; `gpt-5.4` Memory-Blind ECE = `0.221`.
- **Workbenches (`results/human_validation_v21/`)**: `human_validation_100qa_v21.html` (`100` unique, `25/25/25/25`, `0` Stage-1 subtask/filename leaks) and `human_validation_cf_v21.html` (`74` unique, `37 swap + 37 flip`, `74/74` resolved flipped sessions matching model evaluation 1:1, `0` filename leaks).
- **Release Bundles (`dist/`)**: `causalvismem_bupt_gpu_pack.tar.gz` (`669` files, `652/652` lock match, clean extraction passes `20/20` preflight, `0` secrets) & `causalvismem_claude_audit_pack.zip` (`125` files, `125/125` byte-fresh, `0` secrets).
