"""
Data collection module - generates incorrect solutions from LLMs.
Supports: DeepSeek, OpenAI, Anthropic, Gemini, OpenRouter (free models)
"""
import json
import os
import random
from typing import List, Dict, Any
from tqdm import tqdm
from datasets import load_dataset
from openai import OpenAI

from .config import (
    OPENAI_API_KEY, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL,
    ANTHROPIC_API_KEY, GEMINI_API_KEY,
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
    MODELS, COT_PROMPT, RESULTS_DIR
)


def get_client(model_name: str):
    """Get the appropriate API client for a model."""
    config = MODELS[model_name]
    provider = config["provider"]
    
    if provider == "deepseek":
        return OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    elif provider == "openai":
        return OpenAI(api_key=OPENAI_API_KEY)
    elif provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    elif provider == "gemini":
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        return genai.GenerativeModel(config["model"])
    elif provider == "openrouter":
        # OpenRouter uses OpenAI-compatible API
        return OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    elif provider == "ollama":
        # Ollama uses OpenAI-compatible API on localhost
        return OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
    else:
        raise ValueError(f"Unknown provider: {provider}")


def call_llm(client, model_name: str, prompt: str, max_tokens: int = 2048) -> str:
    """Unified LLM call interface for all providers."""
    config = MODELS[model_name]
    provider = config["provider"]
    
    try:
        if provider in ["deepseek", "openai", "openrouter", "ollama"]:
            # OpenRouter and Ollama use same API format as OpenAI
            response = client.chat.completions.create(
                model=config["model"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0
            )
            return response.choices[0].message.content.strip()
        
        elif provider == "anthropic":
            response = client.messages.create(
                model=config["model"],
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text.strip()
        
        elif provider == "gemini":
            response = client.generate_content(prompt)
            return response.text.strip()
        
    except Exception as e:
        print(f"Error calling {model_name}: {e}")
        raise


def extract_answer(text: str) -> str:
    """
    Extract numerical answer from solution text.
    Prioritizes final answer patterns to avoid extracting intermediate numbers.
    """
    import re
    
    # Priority 1: Look for explicit answer markers
    explicit_patterns = [
        r'####\s*([\d,]+(?:\.\d+)?)',  # GSM8K format
        r'\\boxed{([\d,]+(?:\.\d+)?)}', # LaTeX boxed
        r'\*\*([\d,]+(?:\.\d+)?)\*\*',  # Bold markdown
    ]
    for pattern in explicit_patterns:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1].replace(',', '')
    
    # Priority 2: Look for "final answer" type statements (more specific patterns)
    final_answer_patterns = [
        r'(?:final answer|Final answer|FINAL ANSWER)[:\s]+\$?([\d,]+(?:\.\d+)?)',
        r'(?:Therefore|therefore|So|Thus)[,\s]+(?:the )?(?:answer is|total is)?\s*\$?([\d,]+(?:\.\d+)?)',
        r'(?:answer|Answer|ANSWER)(?:\s+is)?[:\s]+\$?([\d,]+(?:\.\d+)?)',
    ]
    for pattern in final_answer_patterns:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1].replace(',', '').replace('$', '')
    
    # Priority 3: Look for "X hours/days/dollars/etc" at the end (common in corrections)
    unit_patterns = [
        r'(\d+(?:\.\d+)?)\s*(?:hours?|days?|dollars?|times?|miles?|minutes?)\s*[.!]?\s*$',
        r'=\s*\$?([\d,]+(?:\.\d+)?)\s*[.!]?\s*$',  # ends with = X
    ]
    # Check last 200 chars for these patterns
    last_portion = text[-500:] if len(text) > 500 else text
    for pattern in unit_patterns:
        matches = re.findall(pattern, last_portion, re.MULTILINE)
        if matches:
            return matches[-1].replace(',', '').replace('$', '')
    
    # Priority 4: Look for numbers near conclusion words
    conclusion_patterns = [
        r'(?:total|Total|spent|has|have|had|left|remaining|makes?|earn(?:ed|s)?)[:\s]+\$?([\d,]+(?:\.\d+)?)',
    ]
    for pattern in conclusion_patterns:
        matches = re.findall(pattern, last_portion)
        if matches:
            return matches[-1].replace(',', '').replace('$', '')
    
    # Fallback: find numbers in last 100 chars (most likely final answer location)
    last_100 = text[-100:] if len(text) > 100 else text
    numbers = re.findall(r'[\d,]+(?:\.\d+)?', last_100)
    if numbers:
        return numbers[-1].replace(',', '')
    
    # Last resort: any number in text
    numbers = re.findall(r'[\d,]+(?:\.\d+)?', text)
    if numbers:
        return numbers[-1].replace(',', '')
    return ""



def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    try:
        # Remove commas and convert to float
        num = float(answer.replace(',', '').replace('$', '').strip())
        if num == int(num):
            return str(int(num))
        return str(num)
    except:
        return answer.strip().lower()


def load_gsm8k(n_samples: int = 300, seed: int = 42) -> List[Dict]:
    """Load GSM8K dataset samples."""
    print("Loading GSM8K dataset...")
    dataset = load_dataset("gsm8k", "main", split="test")
    
    random.seed(seed)
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    
    samples = []
    for idx in tqdm(indices, desc="Processing"):
        item = dataset[idx]
        # Extract gold answer
        answer_text = item["answer"]
        gold = answer_text.split("####")[-1].strip() if "####" in answer_text else ""
        
        samples.append({
            "id": f"gsm8k_{idx}",
            "dataset": "gsm8k",
            "question": item["question"],
            "gold_answer": normalize_answer(gold),
            "full_solution": answer_text
        })
    
    return samples


def load_gsm8k_hard(n_samples: int = 300, seed: int = 42) -> List[Dict]:
    """
    Load GSM8K-Hard subset: filtered for harder problems.
    
    Criteria for "hard" problems:
    - Question length > 100 characters (more complex setup)
    - Solution has 5+ reasoning steps (multi-hop reasoning)
    - Contains multiple mathematical operations
    
    This ensures all models have sufficient errors for statistical validity.
    """
    print("Loading GSM8K-Hard dataset (filtered for difficult problems)...")
    dataset = load_dataset("gsm8k", "main", split="test")
    
    # Filter for hard problems
    hard_indices = []
    for idx, item in enumerate(dataset):
        question = item["question"]
        solution = item["answer"]
        
        # Criteria 1: Long question (complex setup)
        is_long = len(question) > 100
        
        # Criteria 2: Multiple steps in solution (count step indicators)
        step_count = solution.count("<<") + solution.count("\n") // 2
        is_multistep = step_count >= 4
        
        # Criteria 3: Multiple operations (more than 2 calculations)
        calc_count = solution.count("=")
        is_complex = calc_count >= 3
        
        # Include if meets at least 2 of 3 criteria
        criteria_met = sum([is_long, is_multistep, is_complex])
        if criteria_met >= 2:
            hard_indices.append(idx)
    
    print(f"Found {len(hard_indices)} hard problems out of {len(dataset)} total")
    
    random.seed(seed)
    selected = random.sample(hard_indices, min(n_samples, len(hard_indices)))
    
    samples = []
    for idx in tqdm(selected, desc="Processing hard samples"):
        item = dataset[idx]
        answer_text = item["answer"]
        gold = answer_text.split("####")[-1].strip() if "####" in answer_text else ""
        
        samples.append({
            "id": f"gsm8k_hard_{idx}",
            "dataset": "gsm8k_hard",
            "question": item["question"],
            "gold_answer": normalize_answer(gold),
            "full_solution": answer_text
        })
    
    return samples




def load_svamp(n_samples: int = 100, seed: int = 42) -> List[Dict]:
    """Load SVAMP dataset samples for additional baseline."""
    print("Loading SVAMP dataset...")
    try:
        dataset = load_dataset("ChilleD/SVAMP", split="test")
    except:
        # Fallback if dataset name differs
        dataset = load_dataset("svamp", split="test")
    
    random.seed(seed)
    indices = random.sample(range(len(dataset)), min(n_samples, len(dataset)))
    
    samples = []
    for idx in tqdm(indices, desc="Processing"):
        item = dataset[idx]
        # SVAMP has "Body" + "Question" format and "Answer"
        question = item.get("Body", "") + " " + item.get("Question", item.get("question", ""))
        gold = str(item.get("Answer", item.get("answer", "")))
        
        samples.append({
            "id": f"svamp_{idx}",
            "dataset": "svamp",
            "question": question.strip(),
            "gold_answer": normalize_answer(gold),
            "full_solution": ""
        })
    
    return samples


def load_dataset_by_name(name: str, n_samples: int = 100, seed: int = 42) -> List[Dict]:
    """Load dataset by name."""
    if name.lower() == "gsm8k":
        return load_gsm8k(n_samples, seed)
    elif name.lower() == "svamp":
        return load_svamp(n_samples, seed)
    else:
        raise ValueError(f"Unknown dataset: {name}")



def generate_solutions(
    samples: List[Dict],
    model_name: str,
    save_path: str = None
) -> List[Dict]:
    """Generate solutions for samples using specified model."""
    client = get_client(model_name)
    config = MODELS[model_name]
    
    results = []
    correct = 0
    
    print(f"\nGenerating solutions with {model_name}...")
    
    for sample in tqdm(samples, desc="Generating"):
        prompt = COT_PROMPT.format(question=sample["question"])
        
        try:
            solution = call_llm(client, model_name, prompt, config["max_tokens"])
            predicted = normalize_answer(extract_answer(solution))
            is_correct = predicted == sample["gold_answer"]
            
            if is_correct:
                correct += 1
            
            results.append({
                **sample,
                "model": model_name,
                "solution": solution,
                "predicted_answer": predicted,
                "is_correct": is_correct
            })

            
        except Exception as e:
            print(f"Error: {e}")
            results.append({
                **sample,
                "model": model_name,
                "solution": None,
                "predicted_answer": None,
                "is_correct": False,
                "error": str(e)
            })
    
    print(f"\nAccuracy: {correct}/{len(samples)} ({100*correct/len(samples):.1f}%)")
    print(f"Incorrect: {len(samples) - correct}")
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump({
                "model": model_name,
                "accuracy": correct / len(samples),
                "total": len(samples),
                "correct": correct,
                "incorrect": len(samples) - correct,
                "results": results
            }, f, indent=2)
        print(f"Saved to: {save_path}")
    
    return results


def get_incorrect_solutions(results: List[Dict]) -> List[Dict]:
    """Filter to only incorrect solutions."""
    return [r for r in results if not r.get("is_correct", True) and r.get("solution")]


if __name__ == "__main__":
    # Test data collection
    samples = load_gsm8k(n_samples=10)
    print(f"Loaded {len(samples)} samples")
    
    results = generate_solutions(samples, "deepseek")
    incorrect = get_incorrect_solutions(results)
    print(f"Incorrect solutions: {len(incorrect)}")
