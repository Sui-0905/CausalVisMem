# 1. Overall Readiness Verdict

## **MAJOR-REVISIONS**

This is **promising and unusually well-instrumented**, but **not yet paper-draft safe** unless you aggressively constrain the claims and patch several methodological exposure points.

Why **major**, not minor:

- The core empirical signal is real:
  - strong paired gains over ablations,
  - replicated across multiple model families,
  - with frozen protocol and explicit counterfactual metrics.
- But a harsh SIGIR/NeurIPS reviewer will still attack:
  1. **small benchmark size** (mostly \(n=355\), CF \(n=89\), Gemini \(n=318/81\)),
  2. **possible benchmark/task imbalance and ceiling effects** (especially CMC-ABS),
  3. **unclear inferential scope** (“causal” is especially dangerous),
  4. **incomplete apples-to-apples parity across baselines/models**,
  5. **open-ended evaluation weak relative to MCQ gains**.

If you draft now as “we solved multimodal causal memory,” Reviewer #2 will torch it.  
If you draft as “a preregistered, frozen-test evaluation showing that structured visual-state memory is a competitive, token-efficient delivery format that preserves counterfactual sensitivity on this benchmark,” then this can become publishable.

---

# 2. Strongest Bulletproof Contributions

These are the claims most defensible from the digest, with exact numbers you can safely headline.

## A. **Structured visual-state memory matches or beats full-context performance while using far fewer images/tokens**
This is your strongest practical contribution.

### GPT-4.1-mini
- **Full context**: **86.48% acc** \([82.54, 89.86]\), **15,057.7 tokens**, **20.1 images**
- **VisStateMem**: **87.61% acc** \([84.23, 90.99]\), **3,232.1 tokens**, **3.9 images**
- Difference:
  - **+1.13 percentage points** accuracy for VSM vs full context
  - McNemar: **p = 0.683** → **statistically indistinguishable**
  - Roughly **78.5% fewer tokens**
  - Roughly **80.6% fewer images**

### GPT-5.4
- **Full context**: **94.37% acc** \([91.83, 96.62]\), **13,029.8 tokens**, **20.1 images**
- **VisStateMem**: **94.37% acc** \([91.83, 96.62]\), **2,835.6 tokens**, **3.9 images**
- Difference:
  - **0.00 pp**
  - McNemar: **p = 1.0**
  - Roughly **78.2% fewer tokens**
  - Roughly **80.6% fewer images**

### Gemini-3.1-flash-lite
- **Full context**: **91.19% acc** \([88.05, 94.03]\), **29,869.2 tokens**, **20.11 images**
- **VisStateMem**: **93.40% acc** \([90.57, 96.23]\), **6,085.0 tokens**, **3.89 images**
- Difference:
  - **+2.21 pp**
  - McNemar: **p = 0.143** → not significant, but parity is supported
  - Roughly **79.6% fewer tokens**
  - Roughly **80.7% fewer images**

## B. **Visual information and memory are both necessary; removing either causes massive degradation**
This is an excellent ablation story and statistically strong.

### GPT-4.1-mini
- **Visual gain**: **+40.85 pp**, McNemar **p = 5.79e-34**
- **Memory gain**: **+48.73 pp**, **p = 8.52e-40**
- **Pixel gain**: **+12.11 pp**, **p = 4.35e-06**
- **Delivery gain**: **+14.08 pp**, **p = 5.29e-08**

### GPT-5.4-mini
- **Visual gain**: **+40.85 pp**, **p = 2.08e-30**
- **Memory gain**: **+41.97 pp**, **p = 5.04e-29**
- **Pixel gain**: **+13.52 pp**, **p = 5.34e-06**
- **Delivery gain**: **+15.77 pp**, **p = 1.47e-07**

### GPT-5.4
- **Visual gain**: **+45.07 pp**, **p = 2.22e-39**
- **Memory gain**: **+59.72 pp**, **p = 1.15e-58**
- **Pixel gain**: **+12.39 pp**, **p = 3.60e-08**
- **Delivery gain**: **+14.65 pp**, **p = 5.32e-10**

### Gemini-3.1-flash-lite
- **Visual gain**: **+48.11 pp**, **p = 7.07e-39**
- **Memory gain**: **+59.12 pp**, **p = 7.91e-49**
- **Pixel gain**: **+15.72 pp**, **p = 1.80e-10**

This is not a fragile one-model result. The direction is consistent across all reported families.

## C. **VisStateMem materially improves counterfactual consistency over text-only or caption-RAG baselines**
This is the most novel evaluation angle, but you must frame it carefully.

### GPT-4.1-mini counterfactual micro
- **VisStateMem CVC**: **0.7753** (69/89)
- **Caption-RAG CVC**: **0.4719** (42/89)
- **Mem0-style text CVC**: **0.2360** (21/89)
- **Full context CVC**: **0.5843** (52/89)

- **VisStateMem MPFR**: **0.8919** (33/37)
- **Caption-RAG MPFR**: **0.5135**
- **Mem0-style text MPFR**: **0.0000**
- **Full context MPFR**: **0.5676**

### GPT-5.4-mini
- **VisStateMem CVC**: **0.6517**
- **Caption-RAG CVC**: **0.3820**
- **Mem0-style text CVC**: **0.2135**
- **Full context CVC**: **0.5169**

### GPT-5.4
- **VisStateMem CVC**: **0.8427**
- **Full context CVC**: **0.7865**
- **Caption-RAG CVC**: **0.5618**
- **VisStateMem MPFR**: **1.0000** (37/37)

This is a compelling result: structured visual memory is not just efficient, it appears to better preserve sensitivity to state changes than summary-text baselines.

## D. **VisStateMem beats weaker memory-delivery baselines in paired tests**
Again useful and defensible.

### GPT-4.1-mini
- VSM vs caption-RAG:
  - **+11.55 pp**, **p = 2.03e-05**
- VSM vs mem0-style:
  - **+18.31 pp**, **p = 5.68e-10**
- VSM vs no-visual:
  - **+11.55 pp**, **p = 9.81e-06**

### GPT-5.4-mini
- VSM vs full context:
  - **+5.07 pp**, **p = 0.0153**
- VSM vs caption-RAG:
  - **+17.75 pp**, **p = 2.66e-10**
- VSM vs mem0-style text:
  - **+22.25 pp**, **p = 2.74e-13**

### GPT-5.4
- VSM vs caption-RAG:
  - **+14.65 pp**, **p = 1.00e-09**

## E. **Preregistration / frozen-test discipline is a real asset**
This is a strong trust signal:
- **Protocol ID** present
- **6 frozen code files**
- **9 frozen test scenarios**

That alone will not save a weak paper, but it materially improves credibility if described clearly.

---

# 3. Top 5 Adversarial Attacks a Harsh SIGIR Reviewer #2 Will Raise + Concrete Mitigations/Framing

## Attack 1: “This is too small to support broad conclusions.”
### Why they’ll say it
- Main eval sizes are only **355** items for most models, **318** for Gemini.
- CF micro uses only **89** pairs, Gemini only **81**.
- Some per-task slices are much smaller, making task-wise differences noisy.

### Why this is dangerous
Your p-values look impressive because many comparisons are paired and effects are large, but benchmark **scope** is still limited. Reviewer #2 will separate **statistical significance on this set** from **generalizability to multimodal memory at large**.

### Mitigation
- Explicitly say this is a **frozen benchmark-scale study**, not a definitive population estimate.
- Report **exact Ns for every metric** in the main paper, not just appendix.
- Add **bootstrap CIs** for:
  - accuracy deltas,
  - CVC,
  - MPFR,
  - VSR.
- Do **task-stratified macro averages** and maybe **leave-one-scenario-out sensitivity**.
- Frame as:
  > “Across a preregistered frozen testbed, we observe consistent paired gains…”
  not
  > “VisStateMem universally improves multimodal causal memory.”

---

## Attack 2: “Your ‘causal’ language is overblown; these are counterfactual consistency probes, not causal identification.”
### Why they’ll say it
Nothing here identifies a structural causal model from observational interventions in the classical sense. You have:
- controlled prompt/input perturbations,
- counterfactual pairs,
- ablation sensitivity.

That is good, but not “causal proof.”

### Why this is dangerous
This is the single easiest semantic kill-shot if the paper overclaims.

### Mitigation
- Redefine scope:
  - acceptable: **counterfactual sensitivity**, **counterfactual consistency**, **causally-relevant state tracking**
  - dangerous: **causal reasoning solved**, **causal understanding**, **causal inference**
- In intro/abstract, say:
  > “We evaluate whether memory representations preserve information needed for counterfactual visual-state questions.”
- Do not imply identification of true causal mechanisms.
- Add a limitation:
  > “Our benchmark operationalizes causal competence through curated counterfactual perturbations, not formal causal identification.”

---

## Attack 3: “The benchmark may be confounded by shortcut-heavy tasks and ceiling effects, especially CMC-ABS.”
### Why they’ll say it
CMC-ABS is extremely high even in bad conditions:
- GPT-4.1-mini **memory_blind CMC-ABS = 0.9082**
- GPT-5.4 **memory_blind CMC-ABS = 0.9184**
- Gemini memory_blind/text_blind CMC-ABS also ~0.908

That screams **task easiness or annotation prior**. A reviewer will infer that aggregate accuracy may be partly inflated by one insensitive component.

### Why this is dangerous
It weakens the “memory matters” narrative unless task-level heterogeneity is handled honestly.

### Mitigation
- Explicitly disclose CMC-ABS as a **high-baseline / low-discriminability** subtask.
- Report:
  - overall accuracy,
  - **macro-average across tasks**,
  - and maybe **accuracy excluding CMC-ABS**.
- Emphasize the more diagnostic tasks:
  - **EVI-CF**,
  - **VER**,
  - **DVU**,
  - **ESB**.
- Highlight that memory-blind EVI-CF collapses to **0.0** across several models; that is a cleaner diagnostic.
- If possible, include **chance baselines** or answer-distribution entropy.

---

## Attack 4: “Baselines are not fully symmetric or exhaustive.”
### Why they’ll say it
Potential complaints:
- Not every model has every baseline.
  - e.g., Gemini has no caption-RAG/rawpixel/oracle rows.
  - GPT-5.4-mini lacks mem0 pixels.
- Some rows differ in token/image budgets substantially.
- “rawpixel_delivery” and “oracle” sometimes tie full-context, which raises questions about how much benefit comes from representation vs simple visual retrieval.

### Why this is dangerous
A reviewer may say the comparison favors your method through engineering choices rather than principle.

### Mitigation
- State clearly that comparisons are **within-model, paired, same frozen items**, but **not every baseline is available for every provider/model**.
- Avoid cross-model ranking as a scientific claim.
- Frame VSM as one point in a **delivery design space**, not the only valid one.
- Crucially:
  - For GPT-4.1-mini, VSM **does not beat** rawpixel delivery on accuracy (87.61 vs 90.14), though it may improve efficiency differently.
  - For GPT-5.4, VSM/full/rawpixel all tie at **94.37**.
- So do **not** claim representation dominance over raw pixels everywhere.
- Instead claim:
  > “VSM is competitive with raw-pixel delivery and full context while using substantially compressed multimodal input.”

---

## Attack 5: “MCQ gains may not translate to open-ended reasoning; your open-answer evidence is weak.”
### Why they’ll say it
Your open metrics for GPT-4.1-mini are much lower than MCQ:
- full context: **MCQ 0.8648**, **open_j1 0.3803**
- oracle: **MCQ 0.9014**, **open_j1 0.4451**
- VSM: **MCQ 0.8761**, **open_j1 0.4507**
- kappas around **0.43–0.51**

This suggests answer generation quality lags recognition performance.

### Why this is dangerous
A reviewer may argue the benchmark is mostly testing answer selection, not robust explanation or free-form memory use.

### Mitigation
- Be upfront:
  > “Open-ended generation remains substantially harder than MCQ selection.”
- Use open-ended only as **supporting evidence**, not the main headline.
- Do not claim strong gains on free-form reasoning unless you add:
  - more models,
  - more human ratings,
  - clearer inter-rater reliability,
  - and significance tests.
- Frame VSM’s open results conservatively:
  - VSM open_j1 **0.4507** is slightly above full-context **0.3803**, but this is not yet a decisive claim without uncertainty estimates.

---

# 4. Mandatory Limitations & Threats to Validity to Disclose Honestly

These should appear in the paper, not hidden in appendix.

## A. **Benchmark size and representativeness**
- Main test size is modest:
  - **355** items for most OpenAI models,
  - **318** for Gemini,
  - CF micro **89/81** pairs.
- Results may not generalize to:
  - long-horizon memory,
  - video streams,
  - naturalistic multi-session agent use,
  - out-of-domain imagery.

## B. **Counterfactual metrics operationalize only one notion of “causal competence”**
- CVC, VSR, swap-CVC, MPFR are **task-defined proxies**.
- They test whether outputs change appropriately under curated state perturbations.
- They do **not** establish causal identification, invariant mechanism learning, or formal intervention semantics over latent world models.

## C. **Task imbalance / ceiling effects**
- CMC-ABS is near ceiling even under blindness conditions, implying:
  - possible class priors,
  - low sensitivity to memory/visual evidence,
  - inflation of pooled accuracy.
- Aggregate accuracy alone therefore overstates robustness.

## D. **Baseline coverage is uneven across models**
- Not all model families have identical baseline suites.
- Therefore:
  - strongest evidence is **within-model paired comparisons**,
  - weaker evidence is any cross-model generalization.

## E. **Potential dependence among items/scenarios**
- If