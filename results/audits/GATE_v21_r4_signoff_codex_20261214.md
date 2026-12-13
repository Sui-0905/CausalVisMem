**CRITICAL: 0 · HIGH: 0 · MEDIUM: 2 · LOW: 0**

Audited HEAD `a62921351a0ec36b738f97d3c64d408450a6bb7c` with CUDA disabled. No workspace files were mutated. **Two requested invariants remain incomplete**, despite both preflight runs passing.

1. **MEDIUM — Check #19 does not enforce exact 6/7/7 pagination.**  
   [preflight_audit.py:1449](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:1449>) accepts `body_pages=5, references_start_page=6`, and even `1/2`, while retaining `total_pages=7`. In-memory execution of the actual validation code confirmed both bypasses. It correctly rejects `body_pages=0`, `total_pages=999`, and incorrect TeX/Bib SHA-256 bindings. The shipped receipt itself correctly contains **6/7/7, zero fatal errors, and zero overfull boxes**.

2. **MEDIUM — Missing-bridge rejection is incomplete inside `_reconcile_table5_and_ir`.**  
   [preflight_audit.py:620](<C:/Users/21782/OneDrive/Desktop/Y1_summer vacation/research/procvismem/scripts/preflight_audit.py:620>) checks four bridge raw files. Simulating absence of either ablation raw file or the GPT-4.1-mini open-RRG raw file still produces **zero reconciliation mismatches**. Check #20 independently rejects the missing file, limiting the impact.

The remaining requested checks were verified:

| Area | Observed result |
|---|---|
| Git and credentials | Initial and final status output empty, including `--untracked-files=all`; zero tracked sensitive filenames or credential-pattern matches |
| All three archives | Zero stale members, manifest hash mismatches, duplicate members, or unsafe paths |
| GPU bundle | All **14 fig1–fig7 PDF/PNG files** present; archive-only, RAM-mounted CPU preflight **20/20**, without workspace-data fallback |
| Leakage fix | Helper defaults to `include_assistant_window=False`; real S3 and synthetic assistant-only cases return `None`; legacy fallback disclosure present |
| Pixel-L1 | Recomputed unrestricted **28/30, 30/30, 28/30** and scoped **28/30, 28/30, 28/30**; percentages and miss IDs match |
| Boolean parser | Every specified true/false input behaves exactly as requested |
| Negative controls | Dropped Gemini-3.1 backbone rejected; BM25 and Pixel-L1 tampering rejected; InternVL raw-file absence rejected |
| SHA-256 closure | **675 core files + 46 raw files**; independently counted **37,853 rows**; zero missing/extra/changed files |
| Manuscript | Aggregate-protocol wording present; raw counts corroborate **9/9**, **8/8**, exact p-values **0.00390625 / 0.0078125**, answerable **128 / 116**, and Dev **60 + 11 = 71 frames** |

`python -B scripts/preflight_audit.py --no-write` passed **20/20**. **22 distinct tests passed**, including the Round-4 regression using a RAM-only fixture. The remaining 18 tests were not executed under the filesystem restrictions; no fresh TeX compilation was performed.

The two MEDIUM gaps prevent claiming every requested invariant is closed. They do not invalidate the shipped evidence, and the supplied verdict rule permits PASS with no CRITICAL or HIGH findings.

**VERDICT: PASS**
