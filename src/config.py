"""
Configuration for LLM Self-Correction Research.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# API Configuration - Set these as environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# Claude and Gemini APIs (for baselines)
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# OpenRouter API (for free models)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")  # User needs to set this
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Model Settings - Multi-model comparison for baselines
MODELS = {
    # Direct API models
    "deepseek": {"provider": "deepseek", "model": "deepseek-chat", "max_tokens": 2048},
    "gpt-4o": {"provider": "openai", "model": "gpt-4o", "max_tokens": 2048},
    "gpt-4o-mini": {"provider": "openai", "model": "gpt-4o-mini", "max_tokens": 2048},
    "claude-haiku": {"provider": "anthropic", "model": "claude-3-haiku-20240307", "max_tokens": 2048},
    "gpt-3.5": {"provider": "openai", "model": "gpt-3.5-turbo", "max_tokens": 2048},
    "gemini-flash": {"provider": "gemini", "model": "gemini-2.0-flash-exp", "max_tokens": 2048},
    
    # OpenRouter FREE models
    "deepseek-r1": {"provider": "openrouter", "model": "deepseek/deepseek-r1-0528:free", "max_tokens": 2048},
    "llama-3.3-70b": {"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct:free", "max_tokens": 2048},
    "gemma-3-27b": {"provider": "openrouter", "model": "google/gemma-3-27b-it:free", "max_tokens": 2048},
    "gemini-2.0-flash": {"provider": "openrouter", "model": "google/gemini-2.0-flash-exp:free", "max_tokens": 2048},
    "qwen3-coder": {"provider": "openrouter", "model": "qwen/qwen3-coder-480b-a35b:free", "max_tokens": 2048},
    
    # Ollama local models (requires ollama running locally)
    "llama3.2": {"provider": "ollama", "model": "llama3.2", "max_tokens": 2048},
    "llama3.2:3b": {"provider": "ollama", "model": "llama3.2:3b", "max_tokens": 2048},
    "llama2": {"provider": "ollama", "model": "llama2", "max_tokens": 2048},
    "qwen2.5": {"provider": "ollama", "model": "qwen2.5", "max_tokens": 2048},
}





# Experiment Prompts
COT_PROMPT = """Solve this math problem step by step. Show your reasoning clearly.

Question: {question}

Let me solve this step by step:"""

ERROR_DETECTION_PROMPT = """Look at this solution to a math problem. Is the solution correct?

Question: {question}

Solution:
{solution}

Final Answer Given: {predicted_answer}
Correct Answer: (unknown to you)

Analyze the solution carefully. Is there any error in the reasoning or calculation?

Respond with:
VERDICT: CORRECT or INCORRECT
CONFIDENCE: HIGH, MEDIUM, or LOW
EXPLANATION: (brief explanation)"""

ERROR_LOCALIZATION_PROMPT = """This solution contains an error. Identify which step has the error.

Question: {question}

Solution:
{solution}

The solution is INCORRECT. Find the step where the first error occurs.

Respond with:
ERROR_STEP: (step number, e.g., "Step 2")
ERROR_TYPE: CALCULATION, LOGIC, SETUP, or OTHER
EXPLANATION: (what went wrong in that step)"""

ERROR_CORRECTION_WITH_HINT_PROMPT = """This solution has an error in {error_step}. Please fix it.

Question: {question}

Solution with error:
{solution}

The error is in {error_step}. Please provide the corrected solution from that step onwards.

Corrected solution:"""

INTRINSIC_CORRECTION_PROMPT = """Please verify your previous solution and correct any errors you find.

Question: {question}

Your previous solution:
{solution}

Your previous answer: {predicted_answer}

Please carefully check each step. If you find any errors, provide the corrected solution and final answer.
If the solution is correct, confirm it.

Verification and correction:"""

ITERATIVE_REFLECTION_PROMPT = """Reflect on this solution once more. Is it correct?

Question: {question}

Current solution:
{solution}

Current answer: {predicted_answer}

Think again carefully. Check for any errors in logic or calculation.
Provide your final verified answer:"""

# Paths
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
