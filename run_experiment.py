#!/usr/bin/env python3
"""
Main script for LLM Self-Correction Research.
Runs the complete experimental pipeline.
"""
import argparse
import json
import os
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(__file__))

from src.data_collector import load_gsm8k, load_gsm8k_hard, generate_solutions, get_incorrect_solutions
from src.experiments import SelfCorrectionExperiment
from src.config import RESULTS_DIR


def run_experiment(
    model: str = "deepseek",
    n_samples: int = 100,
    seed: int = 42,
    dataset: str = "gsm8k"
):
    """Run the complete self-correction experiment pipeline."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("="*70)
    print("LLM SELF-CORRECTION RESEARCH")
    print("Decomposing Error Detection vs Localization vs Correction")
    print("="*70)
    
    print(f"\nConfiguration:")
    print(f"  Model: {model}")
    print(f"  Dataset: {dataset}")
    print(f"  Samples: {n_samples}")
    print(f"  Seed: {seed}")
    print("="*70)
    
    # Step 1: Load dataset
    print(f"\n[Phase 1] Loading {dataset} dataset...")
    if dataset == "gsm8k_hard":
        samples = load_gsm8k_hard(n_samples=n_samples, seed=seed)
    else:
        samples = load_gsm8k(n_samples=n_samples, seed=seed)
    print(f"Loaded {len(samples)} samples")
    
    # Step 2: Generate solutions and collect incorrect ones
    print(f"\n[Phase 2] Generating solutions with {model}...")
    solutions_path = os.path.join(
        RESULTS_DIR, f"solutions_{model}_{dataset}_{timestamp}.json"
    )
    results = generate_solutions(samples, model, save_path=solutions_path)
    
    incorrect = get_incorrect_solutions(results)
    print(f"\nCollected {len(incorrect)} incorrect solutions for analysis")
    
    if len(incorrect) == 0:
        print("No incorrect solutions found! Model achieved 100% accuracy.")
        return
    
    # Step 3: Run self-correction experiments
    print(f"\n[Phase 3] Running Self-Correction Experiments...")
    experiment = SelfCorrectionExperiment(model)
    
    exp_results_path = os.path.join(
        RESULTS_DIR, f"self_correction_{model}_{dataset}_{timestamp}.json"
    )
    exp_results = experiment.run_full_experiment(
        incorrect, 
        dataset_name=dataset,
        save_path=exp_results_path
    )
    
    # Final summary
    print("\n" + "="*70)
    print("EXPERIMENT COMPLETE")
    print("="*70)
    print(f"\nResults saved to:")
    print(f"  Solutions: {solutions_path}")
    print(f"  Experiments: {exp_results_path}")
    
    return exp_results




def compare_models(models: list, n_samples: int = 100, seed: int = 42):
    """Run experiments on multiple models and compare."""
    all_results = {}
    
    for model in models:
        print(f"\n{'#'*70}")
        print(f"# Testing Model: {model}")
        print('#'*70)
        
        results = run_experiment(model=model, n_samples=n_samples, seed=seed)
        if results:
            all_results[model] = results["summary"]
    
    # Print comparison
    print("\n" + "="*70)
    print("MODEL COMPARISON SUMMARY")
    print("="*70)
    
    print(f"\n{'Model':<15} {'Detection':<12} {'Intrinsic':<12} {'With Hint':<12} {'Iterative':<12}")
    print("-"*63)
    
    for model, summary in all_results.items():
        det = summary["error_detection"]["accuracy"] * 100
        intr = summary["intrinsic_correction"]["success_rate"] * 100
        hint = summary["correction_with_hint"]["success_rate"] * 100
        iter_ = summary["iterative_reflection"]["success_rate"] * 100
        
        print(f"{model:<15} {det:>10.1f}% {intr:>10.1f}% {hint:>10.1f}% {iter_:>10.1f}%")
    
    # Save comparison
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    compare_path = os.path.join(RESULTS_DIR, f"comparison_{timestamp}.json")
    with open(compare_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nComparison saved to: {compare_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="LLM Self-Correction Research"
    )
    
    parser.add_argument(
        "--model", type=str, default="deepseek",
        choices=[
            # Direct API models
            "deepseek", "gpt-4o", "gpt-4o-mini", "gpt-3.5", "claude-haiku", "gemini-flash",
            # OpenRouter FREE models
            "deepseek-r1", "llama-3.3-70b", "gemma-3-27b", "gemini-2.0-flash", "qwen3-coder",
            # Ollama local models
            "llama3.2", "llama3.2:3b", "llama2", "qwen2.5"
        ],
        help="Model to test"
    )
    parser.add_argument(
        "--dataset", type=str, default="gsm8k",
        choices=["gsm8k", "gsm8k_hard"],
        help="Dataset to use (gsm8k or gsm8k_hard for harder problems)"
    )
    parser.add_argument(
        "--samples", type=int, default=100,
        help="Number of samples"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Compare all models"
    )
    
    args = parser.parse_args()
    
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    if args.compare:
        compare_models(
            models=["deepseek", "gpt-4o", "gpt-3.5"],
            n_samples=args.samples,
            seed=args.seed
        )
    else:
        run_experiment(
            model=args.model,
            n_samples=args.samples,
            seed=args.seed,
            dataset=args.dataset
        )
