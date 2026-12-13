The reported numerical results reproduce, but **two HIGH findings remain**. The fixes and release are not ready to pass this audit.

All execution used CPU with `CUDA_VISIBLE_DEVICES=""` set inside Python before project imports. Bytecode and pytest caching were disabled. No workspace files were changed.

**CRITICAL — None**

**HIGH**

1. **Assistant-turn leakage remains in the upload tagger.**  
   [src/memory_agents.py:1169](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/memory_agents.py:1169>) constructs an assistant-inclusive window; the fallback at line 1187 still classifies it.

   Concrete checks:
   - Neutral user upload + assistant `"Approved."` → `APPROVED_BENCHMARK`.
   - Neutral user upload + assistant `"Flagged."` → `REJECTED_STATE`.
   - In the actual release, `crafts_daily_02`, Session 3 becomes `REJECTED_STATE` because the assistant mentions a **previously** flagged attempt. Removing assistant turns changes that tag to `None`. See [sessions.json:141](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/data/release_v21/crafts_daily_02/sessions.json:141>).

   This affected four upload evaluations across the original and relevant flip variants. Removing assistant-dependent labels **did not change either reported Pixel-L1 result**, but the claimed leakage fix is incomplete.

2. **The GPU bundle cannot satisfy its advertised preflight verification.**  
   [scripts/pack_bupt_bundle.py:102](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/pack_bupt_bundle.py:102>) excludes PNGs and PDFs. The shipped tarball therefore lacks both `fig7_ir_and_flip_asymmetry.pdf` and `.png`, which [scripts/preflight_audit.py:458](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:458>) requires.

   An archive-membership-backed, read-only check returned `_reconcile_table5_and_ir == (1, 232)`. `--gpu-bundle-mode` only changes raw-record verification; it does not exempt this failure. The pack’s “20/20 … out-of-the-box” claim at [pack_bupt_bundle.py:4](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/pack_bupt_bundle.py:4>) is therefore false.

**MEDIUM**

1. **Numerical reconciliation remains incomplete despite the “exhaustive” description.**  
   At [preflight_audit.py:552](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:552>), Pixel-L1 counts are compared against constants rather than recomputed. Percentages and miss IDs are unchecked. At [preflight_audit.py:584](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:584>), absent raw files are silently skipped; only four bridge hit totals are inspected.

   In-memory negative controls produced:

   | Mutation | Result |
   |---|---|
   | Remove Gemini section from Table 5 | Rejected |
   | Tamper BM25 MRR | Rejected |
   | Tamper unrestricted/scoped Pixel-L1 hit count | Rejected |
   | Tamper InternVL persistent-rejection count | Rejected |
   | Change a checked raw `mcq_correct` flag | Rejected |
   | Change Pixel-L1 percentage or miss IDs | **Accepted** |
   | Remove a checked raw file | **Accepted by this reconciler** |
   | Remove Gemini-3.1 section from Table 1 | **Check #17 still passes**, `767+236` cells |

   Check #20 would separately catch ordinary locked-file deletion or modification. These are deficiencies in numerical reconciliation, not evidence that the current metrics are wrong. The shipped regression test also stops after its BM25 control; its advertised Pixel-L1 control is absent. See [tests/test_external_baselines.py:846](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/tests/test_external_baselines.py:846>).

2. **Check #19 does not validate receipt page-count consistency.**  
   [preflight_audit.py:1400](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:1400>) ignores `total_pages` and `references_start_page`, and accepts any `body_pages <= 6`. In-memory receipts with `total_pages=999` or `body_pages=0` still passed. Fatal-error, overfull-box and source-hash mutations correctly failed.

3. **The Boolean parser is not fully strict for malformed numeric outputs.**  
   The requested `"false"`, `"0"` and `False` cases all correctly return `False`. However, [src/eval_harness.py:372](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/src/eval_harness.py:372>) accepts arbitrary numeric truthiness: `2`, `-1`, `0.5` and `NaN` all return `True`. Thus malformed judge output such as `{"correct": -1}` still fails open.

4. **The manuscript overgeneralizes Gemini-3.1’s denominator and scenario test.**  
   [paper/main.tex:127](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/paper/main.tex:127>) associates the cloud range with “9/9 scenarios, \(p=0.00391\)” and answerable `n=128`. Gemini-3.1 actually has **8 scenarios**, scenario \(p=0.00781\), and **116 answerable items**; its 6.0% is **7/116**. The professor report already distinguishes the eight-scenario case.

5. **The bridge does not isolate individual prompt/option effects.**  
   [paper/main.tex:82](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/paper/main.tex:82>) claims such isolation, while [main.tex:120](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/paper/main.tex:120>) describes simultaneous changes to prompts, histories, option order and nuggets. The bridge measures their aggregate protocol change; it cannot attribute that change separately to prompts or options.

**LOW**

- **Git is not clean, and the audit archive omits the existing untracked report.**  
  Initial and final status both contained:
  `?? results/audits/GATE_v21_r4_reverify_codex_20261214.md`

  That file is absent from the audit ZIP, whose packer includes `results/audits/`. Consequently, the current cleanliness/freshness claim in [[withdrawn internal report]:55](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/[withdrawn internal report]:55>) needs qualification. This file predated my audit.

**None — independently verified results**

| Check | Verified outcome |
|---|---|
| Unrestricted 64×64 Pixel-L1 | **28/30 Orig, 30/30 Flip, 28/30 MPFR** |
| `ev_sessions_scoped` Pixel-L1 | **28/30 Orig, 28/30 Flip, 28/30 MPFR** |
| Original misses in both pools | `culinary_02_evicf_080`, `repair_assembly_01_evicf_075` |
| InternVL VSM persistent rejection | **10/15**, explicitly requiring original/counterfactual `pred_choice` equality |
| Core closure | **675/675** files; zero missing, extra or changed files |
| Frozen/GPU/bridge raw lock | **46/46** files; hashes, byte sizes and row counts match |
| Raw evaluation rows | **32,839 + 5,014 = 37,853** |
| Raw MCQ correctness | **37,853/37,853** agree with protocol-appropriate gold choices |
| Metric regeneration | All seven main models, both bridges, archived and clean open-RRG sections match shipped metrics |
| ECE provenance | **6,285 + 1,448 + 509** cache lookups match ledger confidences using SQLite `mode=ro&immutable=1` |
| TeX receipt | **6 body / 7 total pages**, zero fatal errors/overfull boxes; both raw source hashes match |

The bridge ledger contains **3,796 entries totaling $2.952036**, correctly rounding to **$2.9520**. Provider attribution is **3,195 OpenAI entries / $2.914863** plus **601 DeepSeek entries / $0.037173**.

Archive verification, including each internal manifest:

| Bundle | File members, including manifest | Stale archived members | Detected credentials |
|---|---:|---:|---:|
| Overleaf ZIP | 14 | 0 | 0 |
| Claude audit ZIP | 295 | 0 | 0 |
| GPU tarball | 679 | 0 | 0 |

Overleaf’s documented path rewrite was accounted for. The audit ZIP includes all **46 required raw files**, Table 5, diagnostics, receipt, and updated scripts/docs. No `.env` or real `providers.yaml` was present. Coordinator keys in full bundles are documented annotation mappings.

Both the Git index and committed HEAD contain **1,384 files**, with zero forbidden filenames and zero matches in the credential-signature scans. HEAD is `980a76a0d11a3b6eddcee5bed1aab21c2b800fab`.

The qualified caption range, `w/o E` model-specific changes, token savings and Gemini **“matching”** wording reproduce. All **31 citation keys** resolve without duplicates. The bibliography helper writes a separate output at [generate_verified_bib.py:79](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/generate_verified_bib.py:79>); it does not overwrite the canonical bibliography. The checked contemporary references match their primary records: [MemEye](https://arxiv.org/abs/2605.15128), [MemLens](https://arxiv.org/abs/2605.14906), [DeliverMem](https://arxiv.org/abs/2609.32590). Venue format and deadlines match the [official Resources call](https://sigir2027.org/pages/submit-resource.html).

Execution results:

- **Preflight `--no-write`: 20/20 passed**, exit 0.
- **Pytest**, with `-p no:cacheprovider --capture=sys`: **21 passed, 19 setup errors**, exit 1. All 19 errors arose because the read-only sandbox provides no writable temporary directory. Full-suite success is therefore **unverified**.
- TeX compilation was not rerun; the receipt and source hashes were verified.

**VERDICT: FAIL**
