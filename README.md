# LLM Self-Correction Research

This repository contains the code and data for the paper:

**"Decomposing LLM Self-Correction: The Accuracy-Correction Paradox and Error Depth Hypothesis"**

## Abstract

We decompose LLM self-correction into error detection, localization, and correction, revealing a striking Accuracy-Correction Paradox: weaker models achieve 1.6× higher intrinsic correction rates than stronger models. We propose the Error Depth Hypothesis to explain this phenomenon.

## Key Findings

- **Accuracy-Correction Paradox**: DeepSeek (94% accuracy) has the lowest correction rate (16.7%), while GPT-3.5 (66% accuracy) corrects 26.8% of errors
- **Detection ≠ Correction**: GPT-3.5 detects 81.5% of errors but corrects only 26.8%
- **Hints Hurt**: Model-generated error hints decrease correction rates
- **Iterative Reflection Helps**: Multi-round prompting improves correction 3× for weaker models

## Project Structure

```
├── src/
│   ├── config.py          # API configuration and prompts
│   ├── data_collector.py  # Data loading and LLM calls
│   ├── experiments.py     # Experiment runner
│   └── statistics.py      # Statistical analysis
├── paper/
│   └── main.tex           # Paper source
├── results/               # Experiment results (not tracked)
└── run_experiment.py      # Main entry point
```

## Usage

```bash
# Run experiment on GSM8K-Complex
python run_experiment.py --model deepseek --dataset gsm8k_hard --samples 500

# Available models: deepseek, gpt-4o, gpt-4o-mini, gpt-3.5, claude-haiku
```

## Citation

```bibtex
@article{selfcorrection2024,
  title={Decomposing LLM Self-Correction: The Accuracy-Correction Paradox and Error Depth Hypothesis},
  author={Anonymous},
  journal={arXiv preprint},
  year={2024}
}
```

## License

MIT License
