#!/usr/bin/env python3
"""
Analyze experiment results and generate LaTeX tables.
"""
import os
import json
import glob
from collections import defaultdict
from src.statistics import binomial_ci, format_ci, compare_proportions

RESULTS_DIR = "results"

def load_results():
    """Load all self-correction result files."""
    files = glob.glob(os.path.join(RESULTS_DIR, "self_correction_*.json"))
    data = []
    
    for f in files:
        try:
            with open(f, 'r') as fp:
                res = json.load(fp)
                # Ensure dataset field exists (backwards compatibility)
                if "dataset" not in res:
                    if "gsm8k_hard" in f:
                        res["dataset"] = "gsm8k_hard"
                    else:
                        res["dataset"] = "gsm8k"
                data.append(res)
        except Exception as e:
            print(f"Error loading {f}: {e}")
    
    return data

def analyze_dataset(data, target_dataset="gsm8k"):
    """Analyze results for a specific dataset."""
    print(f"\n{'='*20} Analysis for: {target_dataset.upper()} {'='*20}")
    
    # Group by model
    model_stats = defaultdict(lambda: {"detection": [], "intrinsic": [], "hint": [], "iterative": []})
    
    for run in data:
        if run.get("dataset") != target_dataset:
            continue
            
        model = run["model"]
        
        # Aggregating raw counts from multiple runs if necessary
        # For now, assumes one run per model, or just takes the latest
        
        # Detection
        det = run.get("detection", [])
        det_corr = sum(1 for d in det if d.get("detection_correct", False))
        det_total = len(det)
        
        # Intrinsic
        intr = run.get("intrinsic_correction", [])
        intr_succ = sum(1 for i in intr if i.get("correction_successful", False))
        intr_total = len(intr)
        
        # Hint
        hint = run.get("correction_with_hint", [])
        hint_succ = sum(1 for h in hint if h.get("correction_successful", False))
        hint_total = len(hint)
        
        # Iterative
        iter_ = run.get("iterative_reflection", [])
        iter_succ = sum(1 for i in iter_ if i.get("final_correct", False))
        iter_total = len(iter_)
        
        model_stats[model] = {
            "detection": (det_corr, det_total),
            "intrinsic": (intr_succ, intr_total),
            "hint": (hint_succ, hint_total),
            "iterative": (iter_succ, iter_total)
        }

    # Print Text Summary
    print(f"{'Model':<15} {'Detection':<15} {'Intrinsic':<15} {'Hint':<15} {'Iterative':<15}")
    print("-" * 80)
    
    latex_rows = []
    
    for model in sorted(model_stats.keys()):
        stats = model_stats[model]
        
        # Format for console
        d_p, _, _ = binomial_ci(*stats["detection"])
        i_p, _, _ = binomial_ci(*stats["intrinsic"])
        h_p, _, _ = binomial_ci(*stats["hint"])
        it_p, _, _ = binomial_ci(*stats["iterative"])
        
        print(f"{model:<15} {d_p:.1%} ({stats['detection'][0]}/{stats['detection'][1]})   "
              f"{i_p:.1%} ({stats['intrinsic'][0]}/{stats['intrinsic'][1]})   "
              f"{h_p:.1%} ({stats['hint'][0]}/{stats['hint'][1]})   "
              f"{it_p:.1%} ({stats['iterative'][0]}/{stats['iterative'][1]})")
        
        # Format for LaTeX
        # Model & Detection & Intrinsic & Hint & Iterative \\
        
        def fmt_latex(succ, total):
            p, lo, hi = binomial_ci(succ, total)
            return f"{p*100:.1f}\% \\scriptsize{{[{lo*100:.1f}, {hi*100:.1f}]}}"
            
        row = f"{model} & {fmt_latex(*stats['detection'])} & {fmt_latex(*stats['intrinsic'])} & {fmt_latex(*stats['hint'])} & {fmt_latex(*stats['iterative'])} \\\\"
        latex_rows.append(row)

    print("\nLaTeX Table Rows:")
    print("\n".join(latex_rows))

if __name__ == "__main__":
    all_data = load_results()
    analyze_dataset(all_data, "gsm8k")
    analyze_dataset(all_data, "gsm8k_hard")
