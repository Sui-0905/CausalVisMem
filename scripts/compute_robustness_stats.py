"""Comprehensive Statistical Robustness Audit (v2.1 — ZERO API cost):
  1. Answerable-Only accuracy (n=269), Selective Abstention F1 & False Abstention Rate (FAR)
  2. Leave-One-Scenario-Out (LOSO) sensitivity range across all 9 Frozen Test scenarios
  3. Three-Domain breakdown (culinary / repair_assembly / crafts_daily) & 5-Task Macro-Average
  4. Paired Counterfactual Bootstrap 95% CIs (CVC, Swap-CVC, MPFR) & McNemar p-values
  5. VisStateMem v3 vs Oracle item-level CF independence check
  6. Open-Ended RRG Cross-Family Dual-Judge McNemar p-values & Bootstrap 95% CIs (gpt-4.1-mini + gpt-5.4)
  7. Dense Neural Retrieval & No-Session-Hint IR Stress Test Recall@k + McNemar p-values
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval_harness import bootstrap_ci, is_abstention_prediction, mcnemar_pvalue  # noqa: E402
from scripts.build_paper_assets import load_run, merge_runs, load_evidence_sessions, compute_retrieval_recall  # noqa: E402


def main() -> None:
    res_root = ROOT / "results"
    release_dir = ROOT / "data" / "release"
    ev_map = load_evidence_sessions(release_dir)

    cf_meta: Dict[str, Dict[str, Any]] = {}
    qa_meta: Dict[str, Dict[str, Any]] = {}
    for sc_dir in sorted(release_dir.iterdir()):
        if (sc_dir / "counterfactuals.json").exists():
            for c in json.loads((sc_dir / "counterfactuals.json").read_text(encoding="utf-8")):
                cf_meta[c["pair_id"]] = c
        if (sc_dir / "qa_verified.json").exists():
            for q in json.loads((sc_dir / "qa_verified.json").read_text(encoding="utf-8")):
                qa_meta[q["question_id"]] = q

    model_run_lists: Dict[str, List[Path]] = {
        "gpt-4.1-mini": [
            res_root / "frozen_test_gpt41mini_full10",
            res_root / "frozen_test_gpt41mini_external6",
        ],
        "gpt-5.4-mini": [
            res_root / "frozen_test_gpt54mini_full6",
            res_root / "frozen_test_gpt54mini_symmetry",
            res_root / "frozen_test_gpt54mini_fair_mem0",
        ],
        "gpt-5.4": [
            res_root / "frozen_test_gpt54_frontier5",
            res_root / "frozen_test_gpt54_fair_mem0",
        ],
        "gemini-3.1-flash-lite": [
            res_root / "frozen_test_gemini31lite_8sc_cached",
            res_root / "frozen_test_gemini31lite_full9",
        ],
        "gemini-3.5-flash-lite": [
            res_root / "frozen_test_gemini35lite_full9",
        ],
        "Qwen3-VL-8B-Instruct": [
            res_root / "frozen_test_Qwen3-VL-8B-Instruct_full7",
            res_root / "frozen_test_Qwen3-VL-8B-Instruct_external",
        ],
        "InternVL3-8B": [
            res_root / "frozen_test_InternVL3-8B_full7",
            res_root / "frozen_test_InternVL3-8B_external",
        ],
    }

    report: Dict[str, Any] = {"models": {}, "open_rrg": {}}

    for model, dirs in model_run_lists.items():
        merged = None
        for d in dirs:
            if (d / "summary.json").exists():
                merged = merge_runs(merged, load_run(d))
        if merged is None:
            continue

        recs = merged["records"]
        main_by_ka: Dict[str, List[Dict[str, Any]]] = {}
        for r in recs:
            if r["arm"] != "counterfactual_swap":
                main_by_ka.setdefault(f"{r['system_name']}::{r['arm']}", []).append(r)

        recalls = compute_retrieval_recall(recs, ev_map)
        print(f"\n==================== {model} ====================")
        m_rep: Dict[str, Any] = {
            "answerable_only": {},
            "abstention_metrics": {},
            "task_macro_avg": {},
            "by_domain": {},
            "loso_range": {},
            "retrieval_recall": recalls,
            "cf_bootstrap_ci": {},
            "vsm_vs_oracle_cf": {},
        }

        keys_to_check = [
            f"full_context_{model}::memory_blind",
            f"full_context_{model}::text_blind",
            f"full_context_{model}::caption_only",
            f"fair_mem0_text_{model}::full",
            f"caption_rag_{model}::full",
            f"fair_mem0_pixels_{model}::full",
            f"full_context_{model}::full",
            f"rawpixel_delivery_{model}::full",
            f"visstatemem_{model}::full",
            f"dense_rawpixel_{model}::full",
            f"dense_visstatemem_{model}::full",
            f"dense_rawpixel_nohint_{model}::full",
            f"dense_visstatemem_nohint_{model}::full",
            f"oracle_{model}::oracle",
        ]
        for key in keys_to_check:
            if key not in main_by_ka:
                continue
            sub = main_by_ka[key]

            # 1. Answerable-Only accuracy & Selective Abstention F1 / FAR
            ans_only = [r["mcq_correct"] for r in sub if not qa_meta.get(r["question_id"], {}).get("is_unanswerable", False)]
            m_rep["answerable_only"][key] = round(sum(ans_only) / max(1, len(ans_only)), 4)

            tp = fp = fn = 0
            for r in sub:
                q = qa_meta.get(r["question_id"])
                if not q:
                    continue
                is_unans = bool(q.get("is_unanswerable", False))
                pred_c = r.get("pred_choice")
                pred_abs = is_abstention_prediction(q, pred_c)
                if is_unans and pred_abs:
                    tp += 1
                elif (not is_unans) and pred_abs:
                    fp += 1
                elif is_unans and (not pred_abs):
                    fn += 1
            prec = tp / max(1, tp + fp)
            rec_a = tp / max(1, tp + fn)
            f1_a = 2 * prec * rec_a / max(1e-9, prec + rec_a)
            far = fp / max(1, len(ans_only))
            m_rep["abstention_metrics"][key] = {"sel_abs_f1": round(f1_a, 4), "far": round(far, 4)}

            # 2. Task Macro Avg
            t_accs = []
            for t in ("VER", "ESB", "DVU", "EVI-CF", "CMC-ABS"):
                ts = [r["mcq_correct"] for r in sub if r["task_type"] == t]
                if ts:
                    t_accs.append(sum(ts) / len(ts))
            macro_t = float(np.mean(t_accs))
            m_rep["task_macro_avg"][key] = round(macro_t, 4)

            # 3. Domain breakdown
            dom = {}
            for d in ("culinary", "repair_assembly", "crafts_daily"):
                ds = [r["mcq_correct"] for r in sub if r["domain"] == d]
                dom[d] = round(sum(ds) / max(1, len(ds)), 4)
            m_rep["by_domain"][key] = dom

            # 4. LOSO range
            sids = sorted({r["scenario_id"] for r in sub})
            loso_vals = [sum(r["mcq_correct"] for r in sub if r["scenario_id"] != ds) / max(1, sum(1 for r in sub if r["scenario_id"] != ds)) for ds in sids]
            m_rep["loso_range"][key] = [round(min(loso_vals), 4), round(max(loso_vals), 4)]
            print(
                f"  {key:46s} | AnsOnly={m_rep['answerable_only'][key]*100:5.1f}% FAR={far*100:4.1f}% "
                f"| Macro5T={macro_t*100:5.1f}% | LOSO=[{min(loso_vals)*100:4.1f},{max(loso_vals)*100:4.1f}]"
            )

        # 5. Pair-level CF bootstrap CIs & McNemar significance
        def cf_pair_vec(sys_name: str, itype: str | None = None) -> Dict[str, bool]:
            orig_ok = {r["question_id"]: bool(r["mcq_correct"]) for r in recs if r["system_name"] == sys_name and r["arm"] in ("full", "oracle")}
            out: Dict[str, bool] = {}
            for r in recs:
                if r["system_name"] == sys_name and r["arm"] == "counterfactual_swap" and r["question_id"] in cf_meta:
                    cm = cf_meta[r["question_id"]]
                    if itype and cm.get("intervention_type") != itype:
                        continue
                    base_qid = cm["question_id"]
                    out[r["question_id"]] = bool(orig_ok.get(base_qid, False)) and bool(r["mcq_correct"])
            return out

        for sn in sorted({r["system_name"] for r in recs if r["arm"] == "counterfactual_swap"}):
            all_v = cf_pair_vec(sn)
            sw_v = cf_pair_vec(sn, "image_swap")
            fb_v = cf_pair_vec(sn, "feedback_flip")
            if all_v:
                m_rep["cf_bootstrap_ci"][sn] = {
                    "cvc_ci95": list(bootstrap_ci(list(all_v.values()))),
                    "swap_ci95": list(bootstrap_ci(list(sw_v.values()))) if sw_v else None,
                    "mpfr_ci95": list(bootstrap_ci(list(fb_v.values()))) if fb_v else None,
                }

        v_vsm = cf_pair_vec(f"visstatemem_{model}")
        v_orc = cf_pair_vec(f"oracle_{model}")
        v_fc = cf_pair_vec(f"full_context_{model}")
        if v_vsm and v_orc:
            common = sorted(set(v_vsm) & set(v_orc))
            dis = [p for p in common if v_vsm[p] != v_orc[p]]
            m_rep["vsm_vs_oracle_cf"] = {
                "n": len(common),
                "disagreements": len(dis),
                "vsm_only_wins": sum(1 for p in common if v_vsm[p] and not v_orc[p]),
                "oracle_only_wins": sum(1 for p in common if v_orc[p] and not v_vsm[p]),
            }
        if v_vsm and v_fc:
            common = sorted(set(v_vsm) & set(v_fc))
            p_cf = mcnemar_pvalue([v_vsm[p] for p in common], [v_fc[p] for p in common])
            d_cf = (sum(v_vsm[p] for p in common) - sum(v_fc[p] for p in common)) / max(1, len(common)) * 100.0
            m_rep["vsm_vs_full_cf_mcnemar"] = {"n": len(common), "delta_pp": round(d_cf, 2), "p_value": float(p_cf)}
            print(f"  [CF Significance] VSM vs FullContext CVC: delta={d_cf:+5.1f}pp | McNemar p={p_cf:.4e}")

        report["models"][model] = m_rep

    # 6. Open-Ended RRG significance across all completed Open-RRG runs
    for model, dn in [("gpt-4.1-mini", "frozen_test_gpt41mini_open_rrg"), ("gpt-5.4", "frozen_test_gpt54_open_rrg")]:
        open_p = res_root / dn / "records.jsonl"
        if not open_p.exists():
            continue
        orecs = [json.loads(l) for l in open_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"\n==================== OPEN-ENDED RRG SIGNIFICANCE ({model}) ====================")
        j1_by_s: Dict[str, Dict[str, bool]] = {}
        j2_by_s: Dict[str, Dict[str, bool]] = {}
        for r in orecs:
            if r.get("open_judge_primary") is not None:
                j1_by_s.setdefault(r["system_name"], {})[r["question_id"]] = bool(r["open_judge_primary"])
                j2_by_s.setdefault(r["system_name"], {})[r["question_id"]] = bool(r["open_judge_secondary"])
        rrg_rep: Dict[str, Any] = {}
        for sn in sorted(j1_by_s):
            qids = sorted(j1_by_s[sn])
            m1, lo1, hi1 = bootstrap_ci([j1_by_s[sn][q] for q in qids])
            m2, lo2, hi2 = bootstrap_ci([j2_by_s[sn][q] for q in qids])
            rrg_rep[sn] = {"n": len(qids), "j1_ci95": [m1, lo1, hi1], "j2_ci95": [m2, lo2, hi2]}
            print(f"  {sn:34s} (n={len(qids)}) | J1={m1*100:5.1f}% [{lo1*100:4.1f},{hi1*100:4.1f}] | J2={m2*100:5.1f}% [{lo2*100:4.1f},{hi2*100:4.1f}]")
        vsm_k = f"visstatemem_{model}"
        fc_k = f"full_context_{model}"
        if vsm_k in j1_by_s and fc_k in j1_by_s:
            qids = sorted(set(j1_by_s[vsm_k]) & set(j1_by_s[fc_k]))
            p1 = mcnemar_pvalue([j1_by_s[vsm_k][q] for q in qids], [j1_by_s[fc_k][q] for q in qids])
            p2 = mcnemar_pvalue([j2_by_s[vsm_k][q] for q in qids], [j2_by_s[fc_k][q] for q in qids])
            print(f"  [Open-Recall McNemar] VSM vs FullContext (n={len(qids)}): J1 p={p1:.4e} | J2 p={p2:.4e}")
            rrg_rep["vsm_vs_full_mcnemar"] = {"n": len(qids), "j1_p": float(p1), "j2_p": float(p2)}
        report["open_rrg"][model] = rrg_rep

    out_path = res_root / "paper_assets" / "robustness_stats.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved v2.1 robustness report -> {out_path}")


if __name__ == "__main__":
    main()
