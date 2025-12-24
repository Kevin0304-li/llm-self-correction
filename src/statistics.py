"""
Statistical analysis utilities for self-correction research.
Provides bootstrap confidence intervals, significance tests, and result aggregation.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
import json
from scipy import stats


def bootstrap_ci(successes: int, total: int, n_bootstrap: int = 10000, 
                 confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Calculate bootstrap confidence interval for a proportion.
    
    Returns: (point_estimate, lower_bound, upper_bound)
    """
    if total == 0:
        return 0.0, 0.0, 0.0
    
    # Point estimate
    p = successes / total
    
    # Bootstrap
    np.random.seed(42)
    bootstrap_samples = np.random.binomial(total, p, n_bootstrap) / total
    
    alpha = 1 - confidence
    lower = np.percentile(bootstrap_samples, 100 * alpha / 2)
    upper = np.percentile(bootstrap_samples, 100 * (1 - alpha / 2))
    
    return p, lower, upper


def binomial_ci(successes: int, total: int, confidence: float = 0.95) -> Tuple[float, float, float]:
    """
    Calculate exact binomial (Clopper-Pearson) confidence interval.
    More conservative than bootstrap for small samples.
    
    Returns: (point_estimate, lower_bound, upper_bound)
    """
    if total == 0:
        return 0.0, 0.0, 0.0
    
    p = successes / total
    alpha = 1 - confidence
    
    # Clopper-Pearson exact interval
    if successes == 0:
        lower = 0.0
    else:
        lower = stats.beta.ppf(alpha / 2, successes, total - successes + 1)
    
    if successes == total:
        upper = 1.0
    else:
        upper = stats.beta.ppf(1 - alpha / 2, successes + 1, total - successes)
    
    return p, lower, upper


def format_ci(point: float, lower: float, upper: float, as_percent: bool = True) -> str:
    """Format confidence interval as string."""
    if as_percent:
        return f"{point*100:.1f}% [{lower*100:.1f}%, {upper*100:.1f}%]"
    else:
        return f"{point:.3f} [{lower:.3f}, {upper:.3f}]"


def format_count_and_percent(successes: int, total: int) -> str:
    """Format as 'n/N (XX.X%)'."""
    if total == 0:
        return "0/0 (0.0%)"
    percent = 100 * successes / total
    return f"{successes}/{total} ({percent:.1f}%)"


def fisher_exact_test(a: int, b: int, c: int, d: int) -> Tuple[float, float]:
    """
    Fisher's exact test for 2x2 contingency table.
    Returns: (odds_ratio, p_value)
    
    Table format:
              Success  Failure
    Model A      a        b
    Model B      c        d
    """
    oddsratio, pvalue = stats.fisher_exact([[a, b], [c, d]])
    return oddsratio, pvalue


def compare_proportions(succ1: int, n1: int, succ2: int, n2: int) -> Dict:
    """
    Compare two proportions with multiple statistical tests.
    """
    p1 = succ1 / n1 if n1 > 0 else 0
    p2 = succ2 / n2 if n2 > 0 else 0
    
    # Chi-squared test (for larger samples)
    if n1 >= 5 and n2 >= 5:
        chi2, chi2_p = stats.chi2_contingency([
            [succ1, n1 - succ1],
            [succ2, n2 - succ2]
        ])[:2]
    else:
        chi2, chi2_p = None, None
    
    # Fisher's exact test (for small samples)
    odds_ratio, fisher_p = fisher_exact_test(
        succ1, n1 - succ1,
        succ2, n2 - succ2
    )
    
    return {
        "p1": p1,
        "p2": p2,
        "difference": p1 - p2,
        "odds_ratio": odds_ratio,
        "fisher_p": fisher_p,
        "chi2_p": chi2_p,
        "significant_05": fisher_p < 0.05 if fisher_p else False
    }


def aggregate_results(result_files: List[str]) -> Dict:
    """
    Aggregate results from multiple experiment runs.
    """
    all_results = []
    for f in result_files:
        with open(f, 'r') as fp:
            all_results.append(json.load(fp))
    
    # Aggregate by metric
    aggregated = {
        "n_runs": len(all_results),
        "models": {},
    }
    
    for result in all_results:
        model = result.get("model", "unknown")
        if model not in aggregated["models"]:
            aggregated["models"][model] = {
                "detection_correct": [],
                "detection_total": [],
                "intrinsic_correct": [],
                "intrinsic_total": [],
                "iterative_correct": [],
                "iterative_total": [],
            }
        
        # Count successes
        detection = result.get("detection", [])
        det_correct = sum(1 for d in detection if d.get("detection_correct"))
        aggregated["models"][model]["detection_correct"].append(det_correct)
        aggregated["models"][model]["detection_total"].append(len(detection))
        
        intrinsic = result.get("intrinsic_correction", [])
        int_correct = sum(1 for i in intrinsic if i.get("correction_successful"))
        aggregated["models"][model]["intrinsic_correct"].append(int_correct)
        aggregated["models"][model]["intrinsic_total"].append(len(intrinsic))
        
        iterative = result.get("iterative_reflection", [])
        iter_correct = sum(1 for i in iterative if i.get("final_correct"))
        aggregated["models"][model]["iterative_correct"].append(iter_correct)
        aggregated["models"][model]["iterative_total"].append(len(iterative))
    
    return aggregated


def generate_latex_table(results: Dict[str, Dict], caption: str = "Results") -> str:
    """
    Generate LaTeX table with CIs from results dictionary.
    
    results format: {model_name: {metric: (successes, total), ...}, ...}
    """
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        f"\\caption{{{caption}}}",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Detection} & \\textbf{Intrinsic} & \\textbf{Iterative} \\\\",
        "\\midrule",
    ]
    
    for model, metrics in results.items():
        row = [model]
        for metric in ["detection", "intrinsic", "iterative"]:
            if metric in metrics:
                succ, total = metrics[metric]
                p, lo, hi = binomial_ci(succ, total)
                row.append(f"{succ}/{total} ({p*100:.1f}\\%)")
            else:
                row.append("--")
        lines.append(" & ".join(row) + " \\\\")
    
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}"
    ])
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Example usage
    print("=== Bootstrap CI Example ===")
    p, lo, hi = bootstrap_ci(6, 16)  # GPT-3.5: 6/16 intrinsic
    print(f"GPT-3.5 Intrinsic: {format_ci(p, lo, hi)}")
    
    p, lo, hi = bootstrap_ci(1, 9)  # DeepSeek: 1/9 intrinsic
    print(f"DeepSeek Intrinsic: {format_ci(p, lo, hi)}")
    
    print("\n=== Comparison Test ===")
    comparison = compare_proportions(6, 16, 1, 9)
    print(f"GPT-3.5 (6/16) vs DeepSeek (1/9):")
    print(f"  Fisher's p-value: {comparison['fisher_p']:.4f}")
    print(f"  Odds ratio: {comparison['odds_ratio']:.2f}")
    print(f"  Significant at 0.05: {comparison['significant_05']}")
