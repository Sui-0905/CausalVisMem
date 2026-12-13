# Full Two-Part Adversarial Forensic Audit (`gpt-5.4`)

- Part 1 (Full Source Code Forensic Audit) cost: `$0.1144`
- Part 2 (Full Manuscript, Tables & Untruncated Robustness Stats Audit) cost: `$0.1114`

---

# PART 1: FULL CODE & METHODOLOGY FORENSIC AUDIT

Below is a hostile audit of exactly the code shown. I’m not going to invent issues outside these files, and I’m not going to pretend the code is cleaner than it is.

---

# Executive verdict

There is **no obvious direct ground-truth leakage into agent prompts** in the shown files, and I do **not** see a smoking-gun cheat that hardcodes success for `VisStateMemAgent`.

However, there **are real methodological asymmetries and a few concrete bugs/fragilities**, including one **serious evaluation inconsistency** and one **likely counterfactual-routing bug** that can distort results.

My bottom line:

- **Core claim “a visual-state memory architecture can outperform caption-only / text-memory baselines on visual memory tasks” is *not obviously invalidated*** by the code shown.
- **But** the implementation is **not clean enough to deserve blind trust**, especially if the paper makes strong claims about causal fairness, counterfactual rigor, or baseline parity.
- Rigor score: **6/10**.

---

# 1) CRITICAL BUGS / UNFAIRNESS / LEAKAGE

## C1. `CaptionRAGAgent` and `RawPixelDeliveryAgent` do not correctly implement all declared causal arms
**File:** `src/memory_agents.py`  
**Functions:** `CaptionRAGAgent.answer_question`, `RawPixelDeliveryAgent.answer_question`

### Problem
These agents ignore or partially ignore some evaluation arms that the harness claims exist.

#### `CaptionRAGAgent`
```python
async def answer_question(self, qa: QAItem, arm: str = "full", eval_open: bool = False) -> AgentAnswer:
    ...
    msgs, delivered = _build_interleaved_messages(
        sub_sessions,
        ...
        include_history_images=False,
        caption_map=self.caption_map,
        ...
    )
```
No branch on:
- `arm == "text_blind"`
- `arm == "caption_only"`
- `arm == "memory_blind"`

It always behaves like **caption-only retrieval over retrieved sessions**.

#### `RawPixelDeliveryAgent`
```python
include_history_images=(arm in ("full", "counterfactual_swap")),
caption_map=self.caption_map if arm == "caption_only" else None,
```
But there is no support for:
- `memory_blind`
- `text_blind`

For `text_blind`, this code sets:
- `include_history_images=False`
- `caption_map=None`

That means retrieved sessions are still passed as text with `[Shared a photo]` markers. That is **not** a true “text-blind” analogue unless defined that way very narrowly.

### Why this matters
In `eval_harness.py`, non-`full_context` systems are only run on `["full"]`, so the harness avoids exposing this inconsistency for standard reporting:
```python
run_arms = ["oracle"] if arch == "oracle" else (args.arms if arch == "full_context" else ["full"])
```
That hides the fact that the agent interfaces *claim* to support general `arm` arguments but don’t. This is not a paper-invalidating leak, but it **does undercut claims of a unified 5-arm causal implementation across architectures** if the paper phrases it that way.

### Severity
**Moderate-to-high.** Not direct cheating, but it is implementation/spec mismatch.

---

## C2. Counterfactual retrieval/build mismatch in `DenseVisStateMemAgent` / `DenseRawPixelAgent`
**File:** `src/external_baselines.py`  
**Functions:** `DenseRawPixelAgent.answer_question`, `DenseVisStateMemAgent.answer_question`, `DenseMultimodalRetriever.build`

### Problem
For counterfactual swaps, query image path is swapped at answer time:
```python
q_img = (self.project_root / _apply_swap(qa.query_image_rel, swaps)) if qa.query_image_rel else None
```
But the dense retriever index was built earlier in `finalize_ingestion()` using:
```python
self.dense_retriever.build(
    self.sessions,
    self.caption_map,
    project_root=self.project_root,
    turn_overrides=self.turn_overrides,
    image_swaps=self.image_swaps,
)
```
During normal full run, `self.image_swaps` is whatever was set at reset time. For counterfactual runs in `evaluate_system_on_scenario`, the system is reset before ingestion with `image_swaps={cp.original_image_rel: cp.counterfactual_image_rel}` and then rebuilt, so **for the standard harness path this may be okay**.

But in `DenseRawPixelAgent.answer_question`, they monkeypatch `self.retriever.retrieve` even though `RawPixelDeliveryAgent.finalize_ingestion()` normally builds `self.retriever`, not `dense_retriever`. Here they never rebuild `self.retriever`, only `dense_retriever`. Superclass `answer_question` depends only on `self.retriever.retrieve`, so monkeypatching works.

The real issue is subtler in `DenseVisStateMemAgent` with `mask_session_hints=True`:
- It bypasses superclass retrieval and uses `self.dense_retriever.retrieve(route_q, ...)`.
- But routing logic, visual unit metadata, and selected session sets are computed partly from **stored `visual_units` built from the original session stream**, not from a modality-consistent dense retrieval state.
- In counterfactual `feedback_flip`, `_resolve_session_turns` does affect ingestion, so units are rebuilt correctly.
- In counterfactual `image_swap`, `visual_units` keep original `frame_rel` and captions may reflect swapped image rels depending on `caption_map` lookup at ingest; but unit semantics and later delivery tags may not reflect that the image content was swapped.

### Why this matters
This can create **counterfactual evaluation impurity**: the routing/metadata layer may still reflect original semantic assumptions while only image bytes are swapped. For an intervention that claims “keep text fixed, swap only image,” some of that is intentional. But if captions/units/routing implicitly depend on original image identity, the intervention is not purely controlled.

### Severity
**High methodological concern; borderline critical** if the paper heavily leans on counterfactual image-swap purity.

---

## C3. `OracleCeilingAgent` is not actually restricted to `gold evidence_frames`
**File:** `src/memory_agents.py`  
**Function:** `OracleCeilingAgent.answer_question`

### Problem
Docstring:
```python
"""Upper-bound ceiling receiving ONLY gold evidence_sessions + gold evidence_frames."""
```
Implementation:
```python
ev_set = set(qa.evidence_sessions)
gold_sessions = [s for s in self.sessions if s.session_id in ev_set]

msgs, delivered = _build_interleaved_messages(
    gold_sessions,
    ...
    include_history_images=True,
    caption_map=None,
    ...
)
```
This includes **all images in all gold evidence sessions**, not only `qa.evidence_frames`.

### Why this matters
This inflates the oracle ceiling above what the docstring claims and above a tighter oracle definition. It can:
- make questions seem solvable under oracle when only broader evidence-session context solves them;
- distort “context saturation gap” or “oracle solvability” interpretations.

### Severity
**Critical for interpretation**, though not a leak into the tested agents.

---

## C4. Failure attribution can systematically mislabel errors because `oracle_map` is scenario-local and populated after oracle run only
**File:** `src/eval_harness.py`  
**Functions:** `attribute_failure_stage`, `main`

### Problem
`oracle_map` is populated only after oracle architecture is run:
```python
ordered_archs = (["oracle"] if "oracle" in args.archs else []) + [a for a in args.archs if a != "oracle"]
...
if arch == "oracle":
    for r in recs:
        if r.arm == "oracle":
            oracle_map[r.question_id] = r.mcq_correct
```
This is okay only if oracle is in `args.archs`. If not, `oracle_map` is absent and:
```python
oracle_correct=oracle_map.get(qa.question_id) if oracle_map else None
```
Then `attribute_failure_stage` defaults many failures to:
```python
return "visual_encoding_loss"
```

### Why this matters
If the paper reports lifecycle/failure categories without oracle always run, the taxonomy is partly bogus. It is not leakage, but it is **evaluation overclaim risk**.

### Severity
**Moderate to high.**

---

## C5. `VisStateMemAgent` gets task-specific privileged prompt instructions that baselines do not
**File:** `src/memory_agents.py`  
**Functions:** `_build_interleaved_messages`, `VisStateMemAgent.answer_question`

### Problem
`VisStateMemAgent` system prompt includes task-specific operational rules:
```python
"You are VisStateMem, a native visual-state memory agent. Follow four strict rules:
1. VISUAL SOURCE AUTHORITY ...
2. BI-TEMPORAL PRECISION ...
3. EXACT RULE BINDING ...
4. HONEST ABSTENTION & PERSONALIZED PROTOTYPE MATCHING ..."
```
It also tags inline images with structured metadata:
- `STATUS=...`
- `USER_STANDARD=APPROVED_BENCHMARK` / `REJECTED_STATE`

Meanwhile baseline prompts are much weaker/general:
- `StructuredUpdateMemoryAgent`: `"Answer accurately using the structured memory ledger and attached photos."`
- `LLMConsolidatedMem0Agent`: similarly generic
- `RawPixelDeliveryAgent` / `FullContextMLLM`: generic multimodal memory assistant prompt from `_build_interleaved_messages`

### Why this matters
This is **not leakage**, but it is **unequal task-specific prompt engineering**. The proposed method is not just an architecture change; it also receives a stronger, more diagnostic-targeted reasoning scaffold.

To be blunt: if the paper claims superiority due to memory representation alone, this code does not isolate that.

### Severity
**Critical fairness concern** if the paper claims strict architectural fairness.

---

# 2) MODERATE METHODOLOGICAL CONCERNS

## M1. Gate 1 lexical leakage check is brittle and task-contingent
**File:** `src/leak_gates.py`  
**Function:** `run_gate1_forward_retrieval`

This gate is far from exhaustive.

Problems:
- Token overlap and regex term matching are shallow proxies for leakage.
- For non-`EVI-CF`/non-unanswerable tasks it checks “decisive tokens” from nuggets/choice/gold answer minus question tokens. That misses paraphrases and semantic leakage.
- For `EVI-CF` and abstention items it checks only selected `forbidden_terms` and category terms in evidence text. That’s narrow.
- `ref_toks = ev_toks if qa.task_type in ("ESB", "DVU", "CMC-ABS") else content_tokens(full_text)` means different leak criteria across task types.

This is useful as a heuristic screen, not proof of non-leakage.

---

## M2. Gate thresholds are arbitrary and permissive
**File:** `src/leak_gates.py`  
**Function:** `run_all_gates`

Defaults:
```python
max_blind_hits: int = 1
max_caption_hits: int = 2
max_prior_hits: int = 1
```
On 4 rotations:
- blind arm passes if ≤1 correct
- caption bypass passes if ≤2 correct
- prior passes if ≤1 correct

These thresholds are plausible but not principled in the code. Especially `max_caption_hits=2` is permissive if you later talk about “pixel necessity.”

The note at end partially admits this:
```python
gate3_caption_bypass_passed records whether the item is strictly "caption-proof pixel-level"
WITHOUT hard-discarding valid coarse-visual items
```
So fine, but then don’t oversell gate 3a as a hard anti-shortcut purity filter.

---

## M3. `parse_choice_letter` is permissive and can misparse judge/model outputs
**File:** `src/leak_gates.py`  
**Function:** `parse_choice_letter`

It does:
```python
found = re.findall(r"\b([ABCD])\b", s)
if found:
    return found[0] if "confidence" in s.lower() else found[-1]
```
This can be wrong if the model writes anything with standalone A/B/C/D tokens in rationale. Since prompts try to force short outputs, damage is limited, but the parser is not robust enough to call “scientifically rigorous” without caveat.

---

## M4. `VisStateMemAgent` regex-driven semantics are hand-tuned and brittle
**File:** `src/memory_agents.py`  
**Class:** `VisStateMemAgent`

Patterns like:
- `UPDATE_PAT`
- `IDEAL_PAT`
- `FAIL_EARLY_PAT`
- `FAIL_LATE_PAT`
- `RULE_PAT`
- `RULE_QUERY_PAT`
- `UPDATE_QUERY_PAT`

These are handcrafted task detectors. That is not inherently wrong, but:
- it embeds benchmark-specific priors;
- the proposed system benefits from these priors more than baselines;
- failure to match paraphrases can silently change retrieval/routing behavior.

This is a strong engineering prior, not a neutral memory benchmark test.

---

## M5. `VisStateMemAgent` session routing explicitly uses `"session k"` cues
**File:** `src/memory_agents.py`  
**Function:** `VisStateMemAgent.answer_question`

```python
explicit_sids = {int(m) for m in re.findall(r"session\s+(\d+)", qa.question.lower())}
```
And retriever also boosts explicit session IDs:
```python
if sid in explicit_sids:
    score += 10.0
```
This is fine if session identifiers are intentionally part of the task. But it means retrieval performance can be partly about reading session references, not memory search. To their credit, `external_baselines.py` adds a no-session-hint stress test. That’s good. But unless the paper reports that stress test prominently, main retrieval results are easier than they may sound.

---

## M6. Counterfactual `feedback_flip` changes text but not image semantics, and `VisStateMemAgent` is designed to privilege text labels on images
**Files:** `src/eval_harness.py`, `src/memory_agents.py`

In feedback-flip:
```python
system.reset(caption_map=caption_map, image_swaps=None, turn_overrides=cp.turn_overrides)
```
So same image, changed textual feedback history. `VisStateMemAgent` then may assign different `USER_STANDARD=` tags and deliver same photo with opposite semantic labels. That is the point of the intervention, but it also means the model can answer by **reading relabeled metadata**, not by inferentially learning preference from nuanced history.

That’s not invalid, but it’s a very prompt-mediated operationalization of “experiential memory.”

---

## M7. `StructuredUpdateMemoryAgent` is still a weak baseline
**File:** `src/memory_agents.py`

Yes, the earlier static-summary bug

---

# PART 2: FULL MANUSCRIPT, NUMBERS & SIGIR READINESS AUDIT

Below is the hostile SAC-style audit you asked for. I will not be polite where the manuscript is vulnerable.

---

# Executive verdict

**Bottom line:** this is **substantively stronger than most benchmark/resource submissions**, but it is **not yet reviewer-proof**. The core artifact is interesting, the anti-leakage framing is better than average, and the retrieval-stress-test angle gives it real SIGIR relevance. However, there are still **number inconsistencies, internal overclaims, and predictable attack surfaces**. In current form, I would expect **borderline / weak accept at best**, with a nontrivial chance of rejection if assigned to skeptical reviewers on human validity, causal language, or open reproducibility.

The biggest problem is not that the work is bad. The biggest problem is that the paper **sometimes narrates more certainty than the evidence actually warrants**.

---

# 1. NUMBER CONSISTENCY CHECK

I checked `main.tex`, `table1..4`, `robustness_stats.json`, the deterministic audit log, and `[withdrawn internal report]`.

## 1.1 Hard discrepancies / imprecisions that remain

## A. `main.tex` overstates significance scope for “all five backbones”
In Abstract and Results:

- Claim: removing raw visual history causes **40.9–48.1 pp** drops, **p < 1e-29**
- Claim: caption compression loses **12.1–20.0 pp**, **p < 1e-5**
- Framed as across **all five backbones**

Problem:
- `robustness_stats.json` contains detailed inferential stats only for some paired comparisons:
  - `vsm_vs_full_cf_mcnemar`
  - open recall McNemar
  - bootstrap CIs
- It does **not** contain the per-backbone significance tests for:
  - `FullContext` vs `Text-Blind`
  - `FullContext` vs `Caption-Only`

So the numerical ranges themselves are consistent with Table 1:
- Full vs Text-Blind drops:
  - gpt-4.1-mini: 86.5 − 45.6 = **40.9**
  - gpt-5.4-mini: 82.0 − 41.1 = **40.9**
  - gpt-5.4: 94.4 − 49.3 = **45.1**
  - gemini-3.1-flash-lite: 91.2 − 43.1 = **48.1**
  - gemini-3.5-flash-lite: 91.3 − 44.8 = **46.5**
- Full vs Caption-Only drops:
  - 12.1, 13.5, 12.4, 15.7, 20.0

But the **p-values are unsupported in the provided JSON**, at least from what is exposed here. If these tests exist elsewhere, they are not in the supplied evidence. A hostile reviewer can say the manuscript cites significance without making the tests inspectable.

**Verdict:** not a raw arithmetic contradiction, but an **evidence-traceability discrepancy**.

---

## B. “LOSO stays within ±1.5pp for FullContext and VisStateMem across all five backbones” is false as written
In `main.tex`:
> LOSO sensitivity across the 9 scenarios stays within ±1.5pp for FullContext and VisStateMem v3 across all five backbones

Check `robustness_stats.json` ranges. If “within ±1.5pp” means half-range relative to center, then total range must be ≤3.0pp.

Counterexamples:
- `visstatemem_gpt-4.1-mini::full`: [0.8652, 0.8907]
  - total range = **2.55 pp**
  - half-range = **1.275 pp** → okay
- `dense_visstatemem_gpt-4.1-mini::full`: [0.8683, 0.9028]
  - total range = **3.45 pp**
  - but they exclude dense here, okay
- `full_context_gpt-5.4-mini::full`: [0.8057, 0.8371]
  - total range = **3.14 pp**
  - half-range = **1.57 pp**
  - **exceeds ±1.5pp**
- `visstatemem_gpt-5.4`: [0.9363, 0.9585]
  - total range = **2.22 pp**
  - okay
- `visstatemem_gemini-3.1-flash-lite`: [0.9278, 0.9453]
  - total range = **1.75 pp**, half-range **0.875 pp**
- `full_context_gemini-3.5-flash-lite`: [0.9042, 0.9216]
  - total range = **1.74 pp**, half-range **0.87 pp**

The offending one is **gpt-5.4-mini FullContext**, which is **±1.57 pp**, not within ±1.5 pp.

In `[withdrawn internal report]`, same claim:
> LOSO 留一场景稳健性波动严格收敛在 ±1.5pp 以内

That is also **false**.

**Verdict:** real numerical discrepancy / over-tight summary.

---

## C. “all evaluated architectures within ±1.8pp” is false
In `main.tex`:
> and within ±1.8pp across all evaluated architectures

Counterexample from JSON:
- `dense_visstatemem_gpt-4.1-mini::full`: [0.8683, 0.9028]
  - total range = **3.45 pp**
  - half-range = **1.725 pp** → okay actually within ±1.8
Need half-range >1.8:
- `caption_rag_gpt-5.4-mini::full`: [0.6762, 0.7106]
  - total range = **3.44 pp**, half-range **1.72 pp**
- `full_context_gpt-5.4-mini::full`: half-range **1.57 pp**
- `fair_mem0_text_gpt-4.1-mini::full`: [0.6928, 0.7270]
  - half-range **1.71 pp**
- `full_context_gemini-3.1-flash-lite::caption_only`: [0.7329, 0.7737]
  - total range **4.08 pp**
  - half-range **2.04 pp** → **violates ±1.8 pp**
- `full_context_gemini-3.5-flash-lite::caption_only`: [0.6928, 0.7365]
  - half-range **2.185 pp** → **violates ±1.8 pp**
- `caption_only` is certainly an evaluated architecture.

So this sentence is **plainly false**.

Same issue in `[withdrawn internal report]`:
> 全架构含盲检索亦在 ±1.8pp 以内

Also false.

**Verdict:** genuine inconsistency.

---

## D. Table 4 caption says Recall@$k$ loses “~35–45pp”, but values show up to 50.1pp
`table4_dense_nohint.tex` caption:
> text-only dense retrieval loses ~35--45pp Recall@$k$

But rows show:
- RawPixel: 96.3 → 54.4 = **41.9 pp**
- VisStateMem: 96.9 → 46.8 = **50.1 pp**

And `main.tex` correctly says **41.9–50.1pp**.

`[withdrawn internal report]` also correctly says **41.9–50.1pp**.

So **Table 4 caption is inconsistent with both paper text and data.**

**Verdict:** explicit numeric inconsistency.

---

## E. “delivered images by 80.6% (20.1→3.9)” arithmetic is slightly off
In Abstract:
> delivered images by 80.6% (20.1→3.9)

Compute reduction:
\[
(20.1 - 3.9)/20.1 = 16.2/20.1 = 0.80597...
\]
Rounded to one decimal, **80.6%** is fine.

No issue.

---

## F. “matching or surpassing overall accuracy on all five backbones” is technically true but rhetorically misleading
From Table 1:
- gpt-4.1-mini: VisStateMem 87.6 vs FullContext 86.5 → surpass
- gpt-5.4-mini: 87.0 vs 82.0 → surpass
- gpt-5.4: 94.4 vs 94.4 → match
- gemini-3.1: 93.4 vs 91.2 → surpass
- gemini-3.5: 92.4 vs 91.3 → surpass

Arithmetic fine.

But note Oracle sometimes lower than VisStateMem / FullContext. That is possible because “oracle evidence sessions only” is not a literal upper bound in model behavior, but calling it **Oracle Ceiling** is then conceptually wrong. See below.

---

## G. “Oracle Ceiling” label is inconsistent with values
Table 1 contains rows named **Oracle Ceiling**:
- gpt-4.1-mini Oracle overall 90.1 vs RawPixelDelivery 90.1 and dense rawpixel answerable-only 92.94 elsewhere
- gpt-5.4-mini Oracle 85.4 < VisStateMem 87.0
- gpt-5.4 Oracle 94.4 = VisStateMem/FullContext, but CVC 82.0 < VisStateMem 84.3

If this is an “oracle evidence restriction,” it is **not a ceiling**. It is an **oracle retrieval condition** or **gold evidence sessions condition**. Ceiling implies upper bound. Your own numbers refute that.

This is not a cross-file arithmetic mismatch, but it is a **label/data inconsistency**.

---

## H. `main.tex` says “10+ memory architectures across proprietary and open-weight MLLM families”
But visible results include proprietary models and Gemini/OpenAI only. Open-weight family results are **promised**, not shown in paper/tables.

`[withdrawn internal report]` explicitly says open-weight VLMs are pending:
> 待当前实例释放配额后...即可跑完 Qwen3-VL-8B-Instruct, InternVL3-8B...

So the current manuscript claim is **ahead of the evidence**:
- “we evaluate 10+ memory architectures” — maybe true
- “across proprietary and open-weight MLLM families” — **not supported by presented tables**
- open-weight results are not in supplied tables/JSON.

**Verdict:** content inconsistency between manuscript and supervisor report.

---

## I. “frontier proprietary MLLMs across two model families” is consistent
Two proprietary families visible:
- OpenAI
- Gemini

Fine.

---

## J. Answerable-only FAR range is consistent
`main.tex`:
> 20.4–28.1% False Abstention Rate across all answerable items vs. 0.0–0.4% for VisStateMem v3

From JSON memory-blind FAR:
- gpt-4.1-mini 0.2045
- gpt-5.4-mini 0.2639
- gpt-5.4 0.2788
- gemini-3.1 0.2810
- gemini-3.5 0.2788

VisStateMem FAR:
- 0.0, 0.0, 0.0037, 0.0, 0.0037

Consistent.

---

## K. Answerable-only n=242 for gemini-3.1 is consistent
`main.tex` says:
> n=242 for gemini-3.1-flash-lite

Because that backbone used n=318 total with 76 abstention? Check:
- CMC-ABS for gemini-3.1 has 90.8 on n=?? Actually not enough here, but 318 total from Table 1.
242 answerable implies 76 unanswerable. That seems plausible because some items missing due to failures; not contradicted by supplied files.

No explicit discrepancy found.

---

## L. Table 2 / JSON ablation values match
Spot checks:
- gpt-4.1-mini full CVC 77.5 ↔ CI center 0.7753
- w/o B CVC 75.3 ↔ 0.7528
- w/o E MPFR 81.1 ↔ 0.8108
- gpt-5.4-mini w/o B CVC 70.8 ↔ 0.7079
These are consistent modulo 0.1 rounding.

---

## M. Table 3 / JSON open recall values match
Spot checks:
- gpt-4.1-mini VisStateMem J1 45.1 ↔ 0.4507
- J2 71.0 ↔ 0.7099
- gpt-5.4 FullContext J2 76.3 ↔ 0.7634
Consistent.

---

## N. Table 4 / JSON retrieval and metrics match
- Standard dense RawPixel R@k 96.3 ↔ 0.9634
- Standard dense VSM R@k 96.9 ↔ 0.969
- NoHint RawPixel 54.4 ↔ 0.5437
- NoHint VSM 46.8 ↔ 0.4676
Consistent.

---

## O. “Oracle only wins / VSM only wins” not surfaced in paper
No contradiction; just omitted nuance. But omission weakens the “dominates” rhetoric.

---

## 1.2 Summary list of remaining discrepancies

### Real numeric / wording inconsistencies
1. **LOSO ±1.5pp claim is false** (`main.tex`, `[withdrawn internal report]`) due to `full_context_gpt-5.4-mini::full` half-range ≈ **1.57pp**.
2. **All evaluated architectures within ±1.8pp is false** (`main.tex`, `[withdrawn internal report]`) due to caption-only Gemini rows exceeding that.
3. **Table 4 caption says ~35–45pp Recall@k loss**, but actual range is **41.9–50.1pp**.
4. **“Oracle Ceiling” label is invalid** because oracle rows are not upper bounds.

### Evidence-traceability / support inconsistencies
5. **p-values for Full vs Text-Blind / Caption-Only are asserted but not evidenced in supplied JSON**.
6. **
