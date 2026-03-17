# Konwinski Prize Solver

An AI agent for solving real-world GitHub issues, built for the
[Konwinski Prize](https://www.kaggle.com/competitions/konwinski-prize) Kaggle competition.

## Competition Overview

The Konwinski Prize challenges participants to build an AI agent that can resolve
real-world GitHub issues from a contamination-free version of the
[SWE-bench](https://www.swebench.com/) benchmark. The competition offers $1M for
the first AI to achieve 90% on the benchmark.

**Key constraints:**
- Open-source code and open-weight models only
- No internet access during evaluation
- Must run as a Kaggle notebook
- Each issue must be resolved within 30 minutes

## Architecture

```
src/
  agent.py      - Core agent that generates patches using LLMs
  validator.py  - Solution validation and submission formatting
  main.py       - Pipeline runner integrating agent + validator
  utils.py      - Utility functions
```

## Dataset Schema (SWE-bench)

The competition uses the SWE-bench dataset with these columns:
- `instance_id` - Unique identifier for the issue
- `repo` - GitHub repository (e.g., "django/django")
- `base_commit` - Commit to apply patches against
- `problem_statement` - The issue description
- `hints_text` - Discussion/hints from the issue
- `FAIL_TO_PASS` - Tests that should pass after the fix
- `PASS_TO_PASS` - Tests that must continue passing
- `patch` - Ground truth patch (train set only)
- `test_patch` - Test patch (train set only)

## Scoring

```
score = (a - b - c/10000) / (a + b + c)
```
Where: a = correctly resolved, b = incorrectly resolved, c = skipped

## Usage

### With OpenAI API (for development/testing)

```bash
export OPENAI_API_KEY="your-key"
pip install -r requirements.txt
cd src && python main.py
```

### With local model (for Kaggle submission)

The agent supports local HuggingFace models. For Kaggle, use an open-weight
model like `Qwen/Qwen2.5-Coder-32B-Instruct` or similar.

## Competition Results

The competition closed March 12, 2025. The top score on the private leaderboard
was approximately 5.8% (0.058242), achieved by Eduardo Rocha de Andrade. No team
reached the 90% threshold for the $1M grand prize.

## Status

This is an experimental solver. Key areas for improvement:
- Better prompt engineering with repository context
- Multi-step agentic approach (clone repo, explore code, generate patch)
- Fine-tuning on SWE-bench training trajectories
- Retrieval-augmented generation for relevant code context
