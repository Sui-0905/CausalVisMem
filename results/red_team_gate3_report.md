Below is a red-team audit against the provided `main.tex`, `table1..4`, and the JSON excerpt only.

---

## 1) NUMBER CONSISTENCY: contradictions in prose vs tables/JSON

I am flagging only things that are actually inconsistent or unsupported by the supplied artifacts.

### A. Abstract: “removing raw visual history causes 41--48pp accuracy drops”
This is false as written.

Using **Table 1**, comparing `FullContext` vs `Text-Blind` overall accuracy:

- `gpt-4.1-mini`: 86.5 - 45.6 = **40.9pp**
- `gpt-5.4-mini`: 82.0 - 41.1 = **40.9pp**
- `gpt-5.4`: 94.4 - 49.3 = **45.1pp**
- `gemini-3.1-flash-lite`: 91.2 - 43.1 = **48.1pp**
- `gemini-3.5-flash-lite`: 91.3 - 44.8 = **46.5pp**

So the correct range is **40.9--48.1pp**, not 41--48pp, if you insist on exactness to 0.1pp.

This same issue appears again in Results:

> “removing raw visual history ... degrades accuracy by 41--48pp”

Again should be **40.9--48.1pp**.

---

### B. Abstract: “write-time caption compression loses 12--16pp”
Also false as written.

Using **Table 1**, comparing `FullContext` vs `Caption-Only` overall accuracy:

- `gpt-4.1-mini`: 86.5 - 74.4 = **12.1pp**
- `gpt-5.4-mini`: 82.0 - 68.5 = **13.5pp**
- `gpt-5.4`: 94.4 - 82.0 = **12.4pp**
- `gemini-3.1-flash-lite`: 91.2 - 75.5 = **15.7pp**
- `gemini-3.5-flash-lite`: 91.3 - 71.3 = **20.0pp**

So across all tested backbones, the range is **12.1--20.0pp**, not 12--16pp.

The narrower range is only true if you silently exclude `gemini-3.5-flash-lite`. You did not say that.

This same contradiction reappears in Results:

> “compressing raw pixels into official captions ... still loses 12--16pp”

False given Table 1. It loses **12.1--20.0pp** across the shown backbones.

---

### C. Introduction contributions: “65.6% strictly caption-proof”
Consistent with dataset stats:

- prose says **233/355**
- 233 / 355 = **65.63%**, rounds to **65.6%**

No issue.

---

### D. Dataset stats: “934 raw generated candidates → 376 passed all four gates (40.3% yield) → 355 verified”
Consistent:

- 376 / 934 = **40.26%**, rounds to **40.3%**

No issue.

---

### E. Task counts sum to 355
Reported:

- VER 100
- ESB 54
- DVU 66
- EVI-CF 37
- CMC-ABS 98

Sum = **355**. Fine.

Subcount checks:
- DVU: 24 + 42 = **66**
- CMC-ABS: 12 + 86 = **98**
- CF pairs: 52 + 37 = **89**

All consistent.

---

### F. Human audit percentages are internally inconsistent
You wrote:

> “90.0% (27/30) visual grounding validity and 90.0% (27/30) counterfactual flip validity ...; 3 FAIL in ESB and 1 in DVU”

If “counterfactual flip validity” is **27/30**, that means **3 fails**, not 4.  
Then you say “3 FAIL in ESB and 1 in DVU,” which totals **4 fails**.

So either:
- the 27/30 number is wrong, or
- the “3 FAIL in ESB and 1 in DVU” count is wrong, or
- those fail counts refer to a different criterion than the 27/30 metric, in which case you wrote it ambiguously and misleadingly.

This is a real inconsistency inside `main.tex`.

---

### G. Harness: “Answerable-Only accuracy (n=269, excluding abstention items)”
Consistent with dataset stats:
- total = 355
- abstention items = 86
- 355 - 86 = **269**

No issue.

---

### H. Results: “Memory-Blind accuracy collapses to 10.7--21.2%”
This is **not supported by the supplied JSON** and is partly inconsistent with Table 1 depending on what exactly you mean.

From the supplied JSON excerpt for answerable-only:
- `gpt-4.1-mini` memory-blind = **17.84%**
- `gpt-5.4-mini` memory-blind = **21.19%**

From Table 1 overall:
- `gpt-4.1-mini` memory-blind overall = 37.8%
- `gpt-5.4-mini` = 40.0%
- `gpt-5.4` = 34.6%
- `gemini-3.1-flash-lite` = 32.1%
- `gemini-3.5-flash-lite` = 37.2%

The prose explicitly says **Answerable-Only queries**, so overall numbers are irrelevant. But the lower bound **10.7%** is unsupported by the JSON excerpt you provided. It may exist elsewhere in the truncated JSON, but from the supplied evidence it is **unverifiable**. At minimum, this claim currently lacks support in the materials you gave.

---

### I. Results: “with 73--100% False Abstention Rate”
Again, unsupported by the supplied JSON excerpt.

For answerable-only memory-blind FAR, the excerpt shows only:
- `gpt-4.1-mini` FAR = **0.2045**
- `gpt-5.4-mini` FAR = **0.1642?** actually truncated, so not visible
- For `gpt-4.1-mini`, FAR is certainly **20.45%**, not 73--100%.

Possibilities:
1. you are using a different FAR definition than the JSON’s `far`, or
2. the prose is wrong.

As written, with the provided evidence, this is a contradiction / unsupported metric switch. You cannot state 73--100% when the visible JSON gives 20.45% for the only fully visible case.

---

### J. Results: “LOSO sensitivity across all 9 scenarios remains tightly bounded within ±1.5pp”
This is false for the supplied JSON excerpt.

For `gpt-4.1-mini`, LOSO ranges in JSON imply half-ranges larger than 1.5pp for several methods:

- `visstatemem_gpt-4.1-mini::full`: [0.8652, 0.8907]
  - midpoint 0.87795
  - half-range = **1.275pp** fine
- `dense_visstatemem_gpt-4.1-mini::full`: [0.8683, 0.9028]
  - half-range = **1.725pp** not within ±1.5pp
- `fair_mem0_text_gpt-4.1-mini::full`: [0.6928, 0.7270]
  - half-range = **1.71pp**
- `dense_rawpixel_nohint_gpt-4.1-mini::full`: [0.7044, 0.7363]
  - half-range = **1.595pp**
- `dense_visstatemem_nohint_gpt-4.1-mini::full`: [0.6773, 0.7074]
  - half-range = **1.505pp**

So “across all 9 scenarios remains tightly bounded within ±1.5pp” is false even for the one model family excerpted. You need to either narrow the claim to specific models/architectures or state the actual observed max deviation.

---

### K. Results: “VisStateMem ... cuts read tokens by 78.5--79.6% ... relative to FullContext”
Consistent with Table 1 for the five shown backbones:

Using `(FullContext - VSM)/FullContext`:
- gpt-4.1-mini: (15.1 - 3.2)/15.1 = **78.8%**
- gpt-5.4-mini: (13.0 - 2.8)/13.0 = **78.5%**
- gpt-5.4: (13.0 - 2.8)/13.0 = **78.5%**
- gemini-3.1-flash-lite: (29.9 - 6.1)/29.9 = **79.6%**
- gemini-3.5-flash-lite: same **79.6%**

Fine.

---

### L. Abstract/Intro: “delivered images by ~81% relative to 20-image full-context”
Approximately supported.

From prose elsewhere:
- FullContext images = **20.1**
- VSM images = **3.9**
Reduction = (20.1 - 3.9)/20.1 = **80.6%**

“~81%” is fine.

---

### M. Results: “images from 20.1 to 3.9”
Not verifiable from the supplied tables/JSON. Maybe from another asset. As provided here, unsupported.

---

### N. Results: “matches or exceeds FullContext accuracy on all five backbones”
False.

Compare VSM vs FullContext overall in **Table 1**:
- gpt-4.1-mini: 87.6 > 86.5
- gpt-