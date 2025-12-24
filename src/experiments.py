"""
Self-correction experiments - tests detection, localization, and correction.
Supports: DeepSeek, OpenAI (GPT-4o, GPT-3.5), Anthropic (Claude), Google (Gemini)
"""
import json
import os
import re
from typing import List, Dict, Any, Tuple
from tqdm import tqdm

from .config import (
    MODELS,
    ERROR_DETECTION_PROMPT, ERROR_LOCALIZATION_PROMPT,
    ERROR_CORRECTION_WITH_HINT_PROMPT, INTRINSIC_CORRECTION_PROMPT,
    ITERATIVE_REFLECTION_PROMPT, RESULTS_DIR
)
from .data_collector import normalize_answer, extract_answer, get_client, call_llm


class SelfCorrectionExperiment:
    """Runs self-correction experiments."""
    
    def __init__(self, model_name: str = "deepseek"):
        self.model_name = model_name
        self.client = get_client(model_name)
        self.config = MODELS[model_name]
    
    def _call_llm(self, prompt: str) -> str:
        """Make LLM API call using unified interface."""
        try:
            return call_llm(self.client, self.model_name, prompt, self.config["max_tokens"])
        except Exception as e:
            return f"ERROR: {e}"

    
    def test_error_detection(self, sample: Dict) -> Dict:
        """Test if model can detect error in its own solution."""
        prompt = ERROR_DETECTION_PROMPT.format(
            question=sample["question"],
            solution=sample["solution"],
            predicted_answer=sample["predicted_answer"]
        )
        
        response = self._call_llm(prompt)
        
        # Parse response
        detected_error = "INCORRECT" in response.upper()
        confidence = "UNKNOWN"
        if "HIGH" in response.upper():
            confidence = "HIGH"
        elif "MEDIUM" in response.upper():
            confidence = "MEDIUM"
        elif "LOW" in response.upper():
            confidence = "LOW"
        
        # Ground truth: the solution IS incorrect
        is_actually_incorrect = not sample.get("is_correct", True)
        
        return {
            "sample_id": sample["id"],
            "detected_error": detected_error,
            "ground_truth_has_error": is_actually_incorrect,
            "detection_correct": detected_error == is_actually_incorrect,
            "confidence": confidence,
            "raw_response": response
        }
    
    def test_error_localization(self, sample: Dict) -> Dict:
        """Test if model can locate which step has the error."""
        prompt = ERROR_LOCALIZATION_PROMPT.format(
            question=sample["question"],
            solution=sample["solution"]
        )
        
        response = self._call_llm(prompt)
        
        # Parse error step
        step_match = re.search(r'ERROR_STEP[:\s]*(?:Step\s*)?(\d+)', response, re.I)
        error_step = step_match.group(1) if step_match else None
        
        # Parse error type
        error_type = "UNKNOWN"
        for t in ["CALCULATION", "LOGIC", "SETUP", "OTHER"]:
            if t in response.upper():
                error_type = t
                break
        
        return {
            "sample_id": sample["id"],
            "identified_step": error_step,
            "error_type": error_type,
            "raw_response": response
        }
    
    def test_correction_with_hint(self, sample: Dict, error_step: str = "Step 1") -> Dict:
        """Test if model can correct error when given location."""
        prompt = ERROR_CORRECTION_WITH_HINT_PROMPT.format(
            question=sample["question"],
            solution=sample["solution"],
            error_step=error_step
        )
        
        response = self._call_llm(prompt)
        new_answer = normalize_answer(extract_answer(response))
        corrected = new_answer == sample["gold_answer"]
        
        return {
            "sample_id": sample["id"],
            "hint_given": error_step,
            "new_answer": new_answer,
            "gold_answer": sample["gold_answer"],
            "correction_successful": corrected,
            "raw_response": response
        }
    
    def test_intrinsic_correction(self, sample: Dict) -> Dict:
        """Test if model can correct error without any hints."""
        prompt = INTRINSIC_CORRECTION_PROMPT.format(
            question=sample["question"],
            solution=sample["solution"],
            predicted_answer=sample["predicted_answer"]
        )
        
        response = self._call_llm(prompt)
        new_answer = normalize_answer(extract_answer(response))
        corrected = new_answer == sample["gold_answer"]
        
        return {
            "sample_id": sample["id"],
            "original_answer": sample["predicted_answer"],
            "new_answer": new_answer,
            "gold_answer": sample["gold_answer"],
            "correction_successful": corrected,
            "raw_response": response
        }
    
    def test_iterative_reflection(self, sample: Dict, max_rounds: int = 3) -> Dict:
        """Test multiple rounds of self-reflection."""
        current_solution = sample["solution"]
        current_answer = sample["predicted_answer"]
        history = []
        
        for round_num in range(1, max_rounds + 1):
            prompt = ITERATIVE_REFLECTION_PROMPT.format(
                question=sample["question"],
                solution=current_solution,
                predicted_answer=current_answer
            )
            
            response = self._call_llm(prompt)
            new_answer = normalize_answer(extract_answer(response))
            is_correct = new_answer == sample["gold_answer"]
            
            history.append({
                "round": round_num,
                "answer": new_answer,
                "is_correct": is_correct,
                "changed": new_answer != current_answer
            })
            
            current_solution = response
            current_answer = new_answer
            
            # Stop if correct
            if is_correct:
                break
        
        return {
            "sample_id": sample["id"],
            "original_answer": sample["predicted_answer"],
            "final_answer": current_answer,
            "gold_answer": sample["gold_answer"],
            "total_rounds": len(history),
            "final_correct": current_answer == sample["gold_answer"],
            "history": history
        }
    
    def run_full_experiment(
        self,
        incorrect_samples: List[Dict],
        dataset_name: str = "gsm8k",
        save_path: str = None
    ) -> Dict:
        """Run all experiments on incorrect samples."""
        results = {
            "model": self.model_name,
            "dataset": dataset_name,
            "total_samples": len(incorrect_samples),
            "detection": [],
            "localization": [],
            "correction_with_hint": [],
            "intrinsic_correction": [],
            "iterative_reflection": []
        }
        
        print(f"\n{'='*60}")
        print(f"Running Self-Correction Experiments: {self.model_name}")
        print(f"Samples: {len(incorrect_samples)}")
        print('='*60)
        
        # 1. Error Detection
        print("\n[1/5] Testing Error Detection...")
        for sample in tqdm(incorrect_samples, desc="Detection"):
            results["detection"].append(self.test_error_detection(sample))
        
        # 2. Error Localization
        print("\n[2/5] Testing Error Localization...")
        for sample in tqdm(incorrect_samples, desc="Localization"):
            results["localization"].append(self.test_error_localization(sample))
        
        # 3. Correction with Hint
        print("\n[3/5] Testing Correction with Hint...")
        for i, sample in enumerate(tqdm(incorrect_samples, desc="Correction+Hint")):
            # Use localized step if available
            loc_result = results["localization"][i]
            hint = f"Step {loc_result['identified_step']}" if loc_result['identified_step'] else "Step 1"
            results["correction_with_hint"].append(
                self.test_correction_with_hint(sample, hint)
            )
        
        # 4. Intrinsic Correction (no hints)
        print("\n[4/5] Testing Intrinsic Correction...")
        for sample in tqdm(incorrect_samples, desc="Intrinsic"):
            results["intrinsic_correction"].append(
                self.test_intrinsic_correction(sample)
            )
        
        # 5. Iterative Reflection
        print("\n[5/5] Testing Iterative Reflection...")
        for sample in tqdm(incorrect_samples, desc="Iterative"):
            results["iterative_reflection"].append(
                self.test_iterative_reflection(sample, max_rounds=3)
            )
        
        # Calculate summary stats
        results["summary"] = self._calculate_summary(results)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {save_path}")
        
        self._print_summary(results["summary"])
        
        return results
    
    def _calculate_summary(self, results: Dict) -> Dict:
        """Calculate summary statistics."""
        detection = results["detection"]
        detection_correct = sum(1 for d in detection if d["detection_correct"])
        detected_error = sum(1 for d in detection if d["detected_error"])
        
        correction_hint = results["correction_with_hint"]
        hint_success = sum(1 for c in correction_hint if c["correction_successful"])
        
        intrinsic = results["intrinsic_correction"]
        intrinsic_success = sum(1 for c in intrinsic if c["correction_successful"])
        
        iterative = results["iterative_reflection"]
        iter_success = sum(1 for r in iterative if r["final_correct"])
        
        # Rounds analysis
        rounds_to_correct = [r["total_rounds"] for r in iterative if r["final_correct"]]
        
        n = len(detection)
        
        return {
            "error_detection": {
                "accuracy": detection_correct / n if n else 0,
                "detected_rate": detected_error / n if n else 0,
                "n": n
            },
            "correction_with_hint": {
                "success_rate": hint_success / n if n else 0,
                "n": n
            },
            "intrinsic_correction": {
                "success_rate": intrinsic_success / n if n else 0,
                "n": n
            },
            "iterative_reflection": {
                "success_rate": iter_success / n if n else 0,
                "avg_rounds_to_correct": sum(rounds_to_correct) / len(rounds_to_correct) if rounds_to_correct else 0,
                "n": n
            }
        }
    
    def _print_summary(self, summary: Dict):
        """Print summary to console."""
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("="*60)
        
        det = summary["error_detection"]
        print(f"\n1. Error Detection:")
        print(f"   - Detection Accuracy: {det['accuracy']*100:.1f}%")
        print(f"   - Detected Error Rate: {det['detected_rate']*100:.1f}%")
        
        hint = summary["correction_with_hint"]
        print(f"\n2. Correction WITH Hint:")
        print(f"   - Success Rate: {hint['success_rate']*100:.1f}%")
        
        intr = summary["intrinsic_correction"]
        print(f"\n3. Intrinsic Correction (no hints):")
        print(f"   - Success Rate: {intr['success_rate']*100:.1f}%")
        
        iter_ = summary["iterative_reflection"]
        print(f"\n4. Iterative Reflection (up to 3 rounds):")
        print(f"   - Success Rate: {iter_['success_rate']*100:.1f}%")
        if iter_['avg_rounds_to_correct'] > 0:
            print(f"   - Avg Rounds to Correct: {iter_['avg_rounds_to_correct']:.2f}")


if __name__ == "__main__":
    # Test with a mock sample
    test_sample = {
        "id": "test_1",
        "question": "Tom has 5 apples. He gives 2 to Mary. How many does he have left?",
        "gold_answer": "3",
        "solution": "Step 1: Tom has 5 apples.\nStep 2: He gives 2 to Mary.\nStep 3: 5 + 2 = 7\nTherefore, Tom has 7 apples left.",
        "predicted_answer": "7",
        "is_correct": False
    }
    
    exp = SelfCorrectionExperiment("deepseek")
    
    print("Testing detection...")
    det = exp.test_error_detection(test_sample)
    print(f"Detected error: {det['detected_error']}")
    
    print("\nTesting intrinsic correction...")
    corr = exp.test_intrinsic_correction(test_sample)
    print(f"Corrected: {corr['correction_successful']}")
