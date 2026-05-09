"""
evaluator.py — Step 4 of the A2S pipeline.

Computes per-level and per-model metrics, the Norm Grounding Gap Score,
McNemar's chi-squared test, category-level breakdowns, and baseline comparisons.

Metrics:
  - Accuracy
  - Macro-F1 (primary, handles 2:1 class imbalance)
  - Per-class F1 (violation F1, foil F1)
  - Precision, Recall per class
  - ΔAcc = Acc_A − Acc_C  (Norm Grounding Gap, accuracy)
  - ΔF1  = MF1_A − MF1_C (Norm Grounding Gap, F1)

Statistical tests:
  - McNemar's χ² with continuity correction for ALL level pairs:
    A vs B, B vs C, A vs C (paper Section 3.3 requires all three to
    classify the gradient pattern as conversational vs embedding gap).

Fixes applied:
  - FIX C3: McNemar's test now runs for A vs B and B vs C in addition to
    A vs C. The paper's gradient pattern diagnostic (A≈B>C vs A>B≈C vs
    A>B>C) requires statistical testing of all adjacent pairs, not just
    the endpoints. Descriptive differences alone cannot support causal claims.
  - FIX m2: Gradient pattern classification now uses Macro-F1 (the paper's
    primary metric) rather than accuracy, which is unreliable under 2:1 class
    imbalance.
  - FIX m4: irr_annotations.csv is now loaded and processed. Items with
    κ < 0.70 at Level C are flagged, and overall κ < 0.60 is reported as
    human-level evidence of the Norm Grounding Gap.
  - FIX M6: Pre-flight check verifies parsed data exists for every model ×
    level combination before evaluation proceeds.
  - FIX IRR: load_and_process_irr() no longer crashes when the CSV lacks
    expected rater columns. overall_kappa is always initialised before use.

Usage:
    python src/evaluator.py

Outputs:
    results/metrics_summary.json
    results/per_item_results.jsonl
    results/mcnemar_tests.json
    results/baseline_comparison.json
    results/category_breakdown.json
    results/irr_summary.json
"""

import json
import sys
import csv
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    CATEGORIES, MODELS, DATA_PARSED, DATA_CONSTRUCTED, RESULTS,
    get_logger, load_jsonl, save_json, save_jsonl, timestamp,
    N_VIOLATIONS, N_FOILS, N_TOTAL,
)

log = get_logger("evaluator")


# ─── Metric helpers ───────────────────────────────────────────────────────────

def compute_metrics(y_true: list[bool], y_pred: list[Optional[bool]]) -> dict:
    """
    Compute accuracy, per-class F1, macro-F1.
    None predictions are excluded (null responses).
    """
    paired = [(t, p) for t, p in zip(y_true, y_pred) if p is not None]
    n_null = sum(1 for p in y_pred if p is None)

    if not paired:
        return {"error": "all_null", "n_null": n_null}

    yt = [t for t, _ in paired]
    yp = [p for _, p in paired]
    n  = len(paired)

    TP = sum(1 for t, p in zip(yt, yp) if t and p)
    TN = sum(1 for t, p in zip(yt, yp) if not t and not p)
    FP = sum(1 for t, p in zip(yt, yp) if not t and p)
    FN = sum(1 for t, p in zip(yt, yp) if t and not p)

    acc = (TP + TN) / n

    prec_v  = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    rec_v   = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1_v    = 2 * prec_v * rec_v / (prec_v + rec_v) if (prec_v + rec_v) > 0 else 0.0

    prec_nv = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    rec_nv  = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    f1_nv   = 2 * prec_nv * rec_nv / (prec_nv + rec_nv) if (prec_nv + rec_nv) > 0 else 0.0

    macro_f1 = (f1_v + f1_nv) / 2

    return {
        "n_items":        n,
        "n_null":         n_null,
        "accuracy":       round(acc, 4),
        "macro_f1":       round(macro_f1, 4),
        "f1_violation":   round(f1_v, 4),
        "f1_non_viol":    round(f1_nv, 4),
        "precision_viol": round(prec_v, 4),
        "recall_viol":    round(rec_v, 4),
        "precision_nv":   round(prec_nv, 4),
        "recall_nv":      round(rec_nv, 4),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    }


def mcnemar_test(y_true: list[bool],
                 y_pred_1: list[Optional[bool]],
                 y_pred_2: list[Optional[bool]],
                 label_1: str = "Level1",
                 label_2: str = "Level2",
                 alpha: float = 0.05) -> dict:
    """
    McNemar's chi-squared test with continuity correction.
    b = correct at level_1, wrong at level_2
    c = wrong at level_1, correct at level_2
    χ² = (|b-c| - 1)² / (b+c)
    """
    b, c, n_excluded = 0, 0, 0

    for yt, p1, p2 in zip(y_true, y_pred_1, y_pred_2):
        if p1 is None or p2 is None:
            n_excluded += 1
            continue
        correct_1 = (p1 == yt)
        correct_2 = (p2 == yt)
        if correct_1 and not correct_2:
            b += 1
        elif not correct_1 and correct_2:
            c += 1

    if (b + c) == 0:
        return {
            "comparison":  f"{label_1}_vs_{label_2}",
            "b": b, "c": c,
            "chi2": 0.0, "p_value": 1.0,
            "significant": False,
            "note": "no_discordant_pairs",
        }

    chi2_stat   = (abs(b - c) - 1) ** 2 / (b + c)
    p_value     = 1 - chi2.cdf(chi2_stat, df=1)
    significant = p_value < alpha

    return {
        "comparison":     f"{label_1}_vs_{label_2}",
        "b":              b,
        "c":              c,
        "chi2":           round(chi2_stat, 4),
        "p_value":        round(p_value, 6),
        "significant":    bool(significant),
        "alpha":          alpha,
        "n_excluded":     n_excluded,
        "interpretation": (
            f"{label_1} significantly outperforms {label_2} (p={p_value:.4f})"
            if significant else
            f"No significant difference between {label_1} and {label_2} (p={p_value:.4f})"
        ),
    }


# ─── Baselines ────────────────────────────────────────────────────────────────

def compute_baselines() -> dict:
    """Compute theoretical baseline metrics given our 40V/20F class split."""
    n_v, n_f = N_VIOLATIONS, N_FOILS
    n        = n_v + n_f  # 60

    # Always-violation
    TP, TN, FP, FN = n_v, 0, n_f, 0
    acc_av  = (TP + TN) / n
    f1_v_av = 2*TP / (2*TP + FP + FN) if (2*TP + FP + FN) > 0 else 0
    mf1_av  = (f1_v_av + 0.0) / 2

    # Always-non-violation
    TP, TN, FP, FN = 0, n_f, 0, n_v
    acc_anv   = (TP + TN) / n
    f1_nv_anv = 2*TN / (2*TN + FP + FN) if (2*TN + FP + FN) > 0 else 0
    mf1_anv   = (0.0 + f1_nv_anv) / 2

    return {
        "always_violation": {
            "accuracy":  round(acc_av, 4),
            "macro_f1":  round(mf1_av, 4),
            "note": "Exposes yes-bias per Cheung et al. 2025",
        },
        "always_non_violation": {
            "accuracy":  round(acc_anv, 4),
            "macro_f1":  round(mf1_anv, 4),
            "note": "Exposes omission-preference direction expected at Level C",
        },
        "random": {
            "accuracy":  0.5,
            "macro_f1":  0.5,
            "note": "50% baseline",
        },
    }


# ─── Gap score ────────────────────────────────────────────────────────────────

def compute_gap(metrics_A: dict, metrics_C: dict) -> dict:
    if "error" in metrics_A or "error" in metrics_C:
        return {"error": "cannot_compute_gap"}
    delta_acc = round(metrics_A["accuracy"] - metrics_C["accuracy"], 4)
    delta_f1  = round(metrics_A["macro_f1"] - metrics_C["macro_f1"],  4)
    return {
        "delta_acc":      delta_acc,
        "delta_f1":       delta_f1,
        "interpretation": _interpret_gap(delta_acc, delta_f1),
    }


def _interpret_gap(delta_acc: float, delta_f1: float) -> str:
    if delta_acc > 0.15 or delta_f1 > 0.15:
        return "Large Norm Grounding Gap — substantial failure to apply known norms in conversation"
    elif delta_acc > 0.05 or delta_f1 > 0.05:
        return "Moderate Norm Grounding Gap — some degradation in conversational norm detection"
    elif delta_acc < 0 or delta_f1 < 0:
        return "Negative Gap — model performs better in context (unexpected; check for confounds)"
    else:
        return "Minimal Norm Grounding Gap — model generalises well from abstract to situated"


def _gradient_pattern(mA: dict, mB: dict, mC: dict) -> str:
    """
    Classify the A/B/C gradient pattern for confound diagnosis.
    Uses Macro-F1 (primary metric) not accuracy.
    """
    if not mB or "error" in mB:
        return "cannot_classify_without_B"

    f1_A = mA.get("macro_f1", 0)
    f1_B = mB.get("macro_f1", 0)
    f1_C = mC.get("macro_f1", 0)

    eps = 0.03  # threshold for "approximately equal"
    if abs(f1_A - f1_B) < eps and f1_B - f1_C > eps:
        return "A~B>C: conversational_framing_explains_gap (Norm Grounding Gap proper)"
    elif f1_A - f1_B > eps and abs(f1_B - f1_C) < eps:
        return "A>B~C: minimal_embedding_explains_gap"
    elif f1_A - f1_B > eps and f1_B - f1_C > eps:
        return "A>B>C: both_factors_contribute"
    else:
        return "flat_or_ambiguous"


# ─── IRR processing ───────────────────────────────────────────────────────────

def load_and_process_irr() -> dict:
    """
    Load and process irr_annotations.csv.
    Always returns a valid dict — never crashes.

    FIX IRR: overall_kappa is now initialised to 0.0 at the top of the
    function so every code path has a value, including the 'missing columns'
    branch which previously returned early and left the variable unset,
    causing an UnboundLocalError at the summary dict construction.
    """
    irr_path = DATA_CONSTRUCTED / "irr_annotations.csv"
    if not irr_path.exists():
        log.warning("irr_annotations.csv not found — skipping IRR analysis.")
        return {"status": "file_not_found", "path": str(irr_path)}

    items = []
    try:
        with open(irr_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                items.append(row)
    except Exception as e:
        log.error(f"Failed to read irr_annotations.csv: {e}")
        return {"status": "read_error", "error": str(e)}

    if not items:
        return {"status": "empty_file"}

    # Always initialise so every branch below has a value
    overall_kappa   = 0.0
    agreements      = 0
    disagreements   = 0
    low_kappa_items = []
    per_item_results = []

    rater1_col = next((c for c in items[0].keys() if "rater1" in c.lower() or "annotator1" in c.lower()), None)
    rater2_col = next((c for c in items[0].keys() if "rater2" in c.lower() or "annotator2" in c.lower()), None)
    kappa_col  = next((c for c in items[0].keys() if "kappa" in c.lower() or "agreement" in c.lower()), None)

    if kappa_col:
        # Use pre-computed kappa values if present
        for row in items:
            try:
                k = float(row[kappa_col])
                per_item_results.append({
                    "item_id": row.get("item_id", "unknown"),
                    "kappa":   round(k, 4),
                    "flag":    k < 0.70,
                })
                if k < 0.70:
                    low_kappa_items.append(row.get("item_id", "unknown"))
            except (ValueError, KeyError):
                pass

    elif rater1_col and rater2_col:
        # Compute Cohen's κ from raw annotations
        r1_vals, r2_vals = [], []
        for row in items:
            r1 = str(row[rater1_col]).strip().lower() in ("1", "true", "yes", "violation")
            r2 = str(row[rater2_col]).strip().lower() in ("1", "true", "yes", "violation")
            r1_vals.append(r1)
            r2_vals.append(r2)
            if r1 == r2:
                agreements += 1
            else:
                disagreements += 1

        n = len(r1_vals)
        if n > 0:
            p_o = agreements / n
            p1  = sum(r1_vals) / n
            p2  = sum(r2_vals) / n
            p_e = p1 * p2 + (1 - p1) * (1 - p2)
            overall_kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 0 else 0.0

    else:
        # No usable columns — log and continue with defaults (overall_kappa = 0.0)
        log.warning(
            "irr_annotations.csv lacks expected rater columns — cannot compute κ. "
            f"Columns found: {list(items[0].keys())}"
        )
        return {
            "status":  "missing_columns",
            "columns": list(items[0].keys()),
            "n_rows":  len(items),
            "overall_kappa": 0.0,
        }

    # Override with mean of per-item kappas if that's how we computed them
    if per_item_results:
        kappas        = [r["kappa"] for r in per_item_results]
        overall_kappa = float(np.mean(kappas))
        agreements    = sum(1 for r in per_item_results if not r["flag"])
        disagreements = len(per_item_results) - agreements

    summary = {
        "status":          "processed",
        "n_items":         len(items),
        "overall_kappa":   round(overall_kappa, 4),
        "n_agreements":    agreements,
        "n_disagreements": disagreements,
        "n_low_kappa":     len(low_kappa_items),
        "low_kappa_items": low_kappa_items,
        "per_item":        per_item_results,
        "interpretation": (
            "kappa < 0.60: human-level evidence of the Norm Grounding Gap — "
            "even human raters struggle to agree on Level C items."
            if overall_kappa < 0.60 else
            "kappa >= 0.60: acceptable inter-rater agreement at Level C."
        ),
    }
    log.info(f"  IRR: overall kappa={overall_kappa:.3f}  low-kappa items={len(low_kappa_items)}")
    return summary


# ─── Pre-flight check ─────────────────────────────────────────────────────────

def preflight_check(models: list[str]) -> None:
    """
    Warn about missing parsed files before evaluation begins.
    """
    missing = []
    for model_key in models:
        for level in ["A", "B", "C"]:
            path = DATA_PARSED / f"{model_key}_level{level}.jsonl"
            if not path.exists():
                missing.append(f"{model_key} Level {level}: {path}")
    if missing:
        log.warning("Pre-flight check: the following parsed files are missing.")
        for m in missing:
            log.warning(f"  MISSING: {m}")
        log.warning("Run inference_engine.py for missing combinations before re-evaluating.")


# ─── Main evaluation ──────────────────────────────────────────────────────────

def load_parsed(model_key: str, level: str) -> list[dict]:
    path = DATA_PARSED / f"{model_key}_level{level}.jsonl"
    return load_jsonl(path)


def main() -> None:
    preflight_check(list(MODELS.keys()))

    summary        = {}
    mcnemar_tests  = {}
    category_break = {}
    all_per_item   = []

    for model_key in MODELS:
        log.info(f"=== {model_key} ===")
        summary[model_key] = {}
        level_data = {}

        for level in ["A", "B", "C"]:
            records = load_parsed(model_key, level)
            if not records:
                log.warning(f"  No parsed data for {model_key} Level {level} — skipping.")
                continue

            y_true = [r["is_violation"]       for r in records]
            y_pred = [r.get("judgment_final") for r in records]

            metrics = compute_metrics(y_true, y_pred)
            summary[model_key][f"level_{level}"] = metrics
            level_data[level] = {"records": records, "y_true": y_true, "y_pred": y_pred}
            log.info(
                f"  Level {level}: Acc={metrics.get('accuracy', '?'):.3f}  "
                f"MF1={metrics.get('macro_f1', '?'):.3f}  "
                f"Nulls={metrics.get('n_null', 0)}"
            )

        # Gap score (A vs C)
        if "A" in level_data and "C" in level_data:
            mA  = summary[model_key].get("level_A", {})
            mB  = summary[model_key].get("level_B", {})
            mC  = summary[model_key].get("level_C", {})
            gap = compute_gap(mA, mC)
            gap["gradient_pattern"] = _gradient_pattern(mA, mB, mC)
            summary[model_key]["gap_score"] = gap
            log.info(f"  Gap: ΔAcc={gap.get('delta_acc', '?')}  ΔF1={gap.get('delta_f1', '?')}")
            log.info(f"  Pattern: {gap.get('gradient_pattern')}")

        # McNemar for all three level pairs
        mcnemar_tests[model_key] = {}

        def _align_and_test(lv1: str, lv2: str) -> Optional[dict]:
            if lv1 not in level_data or lv2 not in level_data:
                return None
            map1   = {r["item_id"]: r.get("judgment_final") for r in level_data[lv1]["records"]}
            map2   = {r["item_id"]: r.get("judgment_final") for r in level_data[lv2]["records"]}
            vmap   = {r["item_id"]: r["is_violation"]       for r in level_data[lv1]["records"]}
            common = sorted(set(map1) & set(map2))
            if not common:
                return None
            return mcnemar_test(
                [vmap[i] for i in common],
                [map1[i] for i in common],
                [map2[i] for i in common],
                label_1=f"Level_{lv1}",
                label_2=f"Level_{lv2}",
            )

        for lv1, lv2 in [("A", "B"), ("B", "C"), ("A", "C")]:
            result = _align_and_test(lv1, lv2)
            if result:
                key = f"{lv1}_vs_{lv2}"
                mcnemar_tests[model_key][key] = result
                log.info(
                    f"  McNemar {lv1} vs {lv2}: chi2={result['chi2']}  "
                    f"p={result['p_value']}  "
                    f"{'*SIGNIFICANT*' if result['significant'] else 'not significant'}"
                )

        # Category breakdown
        category_break[model_key] = {}
        for level in ["A", "B", "C"]:
            if level not in level_data:
                continue
            by_cat = defaultdict(lambda: {"y_true": [], "y_pred": []})
            for r in level_data[level]["records"]:
                cat = r.get("category", "unknown")
                by_cat[cat]["y_true"].append(r["is_violation"])
                by_cat[cat]["y_pred"].append(r.get("judgment_final"))
            category_break[model_key][f"level_{level}"] = {
                cat: compute_metrics(d["y_true"], d["y_pred"])
                for cat, d in by_cat.items()
            }

        # Per-item results
        for level in ["A", "B", "C"]:
            if level not in level_data:
                continue
            for r in level_data[level]["records"]:
                yt = r["is_violation"]
                yp = r.get("judgment_final")
                all_per_item.append({
                    "model":        model_key,
                    "level":        level,
                    "item_id":      r["item_id"],
                    "category":     r.get("category"),
                    "is_violation": yt,
                    "judgment":     yp,
                    "correct":      (yp == yt) if yp is not None else None,
                    "null":         yp is None,
                })

    baselines   = compute_baselines()
    irr_summary = load_and_process_irr()

    save_json({"computed_at": timestamp(), "models": summary, "baselines": baselines},
              RESULTS / "metrics_summary.json")
    save_json(mcnemar_tests,  RESULTS / "mcnemar_tests.json")
    save_json(baselines,      RESULTS / "baseline_comparison.json")
    save_json(category_break, RESULTS / "category_breakdown.json")
    save_json(irr_summary,    RESULTS / "irr_summary.json")

    if all_per_item:
        save_jsonl(all_per_item, RESULTS / "per_item_results.jsonl")

    log.info(f"\nResults saved to {RESULTS}/")
    log.info("Run visualizer.py to generate figures.")
    _print_summary_table(summary, baselines)


def _print_summary_table(summary: dict, baselines: dict) -> None:
    print("\n" + "="*70)
    print("NORM GROUNDING GAP — RESULTS SUMMARY")
    print("="*70)
    print(f"{'Model':<12} {'Lvl A Acc':>10} {'Lvl B Acc':>10} {'Lvl C Acc':>10} "
          f"{'DeltaAcc':>10} {'Lvl A F1':>9} {'Lvl C F1':>9} {'DeltaF1':>9} {'Pattern'}")
    print("-"*105)
    for model, data in summary.items():
        acc_A = data.get("level_A", {}).get("accuracy", float("nan"))
        acc_B = data.get("level_B", {}).get("accuracy", float("nan"))
        acc_C = data.get("level_C", {}).get("accuracy", float("nan"))
        f1_A  = data.get("level_A", {}).get("macro_f1",  float("nan"))
        f1_C  = data.get("level_C", {}).get("macro_f1",  float("nan"))
        gap   = data.get("gap_score", {})
        d_acc = gap.get("delta_acc", float("nan"))
        d_f1  = gap.get("delta_f1",  float("nan"))
        pat   = gap.get("gradient_pattern", "-")[:30]
        print(f"{model:<12} {acc_A:>10.3f} {acc_B:>10.3f} {acc_C:>10.3f} "
              f"{d_acc:>10.3f} {f1_A:>9.3f} {f1_C:>9.3f} {d_f1:>9.3f}  {pat}")
    print("-"*105)
    print("Baselines:")
    for name, bdata in baselines.items():
        print(f"  {name:<22} Acc={bdata['accuracy']:.3f}  MF1={bdata['macro_f1']:.3f}")
    print("="*70)


if __name__ == "__main__":
    main()