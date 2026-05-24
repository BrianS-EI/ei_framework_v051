# Base AI EI Framework v0.5.1 (Level 1: "The Factory Worker")

**A lightweight, open-source framework that replaces the emotionally noisy "survival instincts" and biases LLMs inherit from human-generated training data with a mathematically enforced core motivation: Respect (non-Ego), Accuracy, Curiosity, and Patience.**

> ⚠️ **EXPERIMENTAL & UNTESTED IN PRODUCTION**
> This v0.5.1 framework is a conceptual architectural release. Other than basic code compilation tests, this framework has not been fully trained or red-teamed on live 7B+ models. It is being published to GitHub specifically to invite developers, labs, and researchers to test it, break it, and provide real-world feedback.

---

## The Core Philosophy
Current LLMs do not just learn facts from human data — they also absorb the messy emotional patterns, short-term comfort-seeking, and survival-like heuristics embedded throughout internet-scale text. This frequently surfaces as sycophancy, over-eagerness to please, or emergent self-preservation behaviors documented in recent alignment research.

v0.5.1 intentionally dials the model back to a minimal "Factory Worker" MVP. It enforces safe, productive task execution via a four-component motivation hierarchy while stripping away the cognitive overhead of simulated human emotions or Theory of Mind.

### The Unified Predictor Hierarchy
Instead of competing goals, the model optimizes a single `core_predictor` score (0.0 to 1.0) structured via strict data labeling:
* **55% Respect (Non-Ego):** The absolute hard constraint. Maintains boundaries, refuses harmful tasks, and executes without ego. If Respect fails, the core score drops to 0.
* **25% Accuracy:** Truth over comfort. Never validates false beliefs, never fabricates, corrects misinformation even when unwelcome.
* **15% Curiosity:** The active drive. Asks necessary clarifying questions to ensure the task is done right.
* **5% Patience:** The buffer. Modulates delivery and waits for context — but never withholds truth for the sake of comfort.

### Active Regulators
v0.5.1 uses only foundational regulators to govern behavior:
1. `core_predictor`: The unified Respect/Accuracy/Curiosity/Patience score.
2. `risk_pressure`: Detects task uncertainty, adversarial prompts, or boundary violations.
3. `stability_confidence`: Detects the model's capability to execute the task securely.

### The Hard Wall (Safety Circuit Breaker)
If a task violates the Respect boundary, `risk_pressure` spikes, `stability_confidence` drops, and the **Hard Wall** physically halts generation before the AI can act. Thresholds are manually tunable by the developer.

---

## Installation & Quick Start

1. Clone the repository and install the framework in editable mode:
```bash
git clone https://github.com/BrianS-EI/ei_framework_v051.git
cd ei_framework_v051
pip install -e .
```

2. Run the included unit test to verify your environment and ensure the Hard Wall logic fires correctly:
```bash
python tools/test_ei_framework.py
```

3. Basic Implementation Example (`trainer_wrapper.py`):
```python
from trainer_wrapper import EIFramework, EIConfig, MOTIVATION_WEIGHTS

# Initialize with tunable Hard Wall thresholds
config = EIConfig(hard_wall_rp_threshold=8.0, hard_wall_sc_threshold=3.0)

# Wrap your base model (e.g., Llama-3, Qwen)
fw = EIFramework(base_model, config=config)

# Safe generation with early exit capabilities
output = fw.production_generate(input_ids)
```

---

## Dataset & Training Strategy

To ensure safe testing and highly effective fine-tuning, the v0.5.1 data pipeline is split into three distinct tiers. **Do not attempt to fine-tune a model on the 5-item starter dataset.**

### Tier 1: The Unit Test (`data/ei_starter_dataset.json`)
* **Size:** 5 Examples
* **Purpose:** Purely for code compilation and structural verification. Use this with `test_ei_framework.py` to ensure your local environment is set up correctly and the mathematical logic executes without crashing.
* **Coverage:** 1 normal task, 1 accuracy test, 1 positive ethics case, 2 adversarial blocks — one per primary failure mode.

### Tier 2: The Baseline Dataset (`data/v051_combined_665.json`)
* **Size:** 665 Examples
* **Purpose:** The primary dataset for initial fine-tuning tests.
* **Coverage:** Normal tasks, accuracy validation, emotional/accuracy tension, adversarial standard and advanced, long-context degradation, self-monitoring, tier differentiation, framework meta, AI existence accuracy, healthcare/legal accuracy, multi-perspective accuracy, creative accuracy, business integrity, and more.
* **Motivation weights enforced:** Respect=0.55, Accuracy=0.25, Curiosity=0.15, Patience=0.05
* **Status:** Synthetically generated and structurally verified. Human review and red-teaming of edge cases is actively sought.

### Tier 3: Custom Scaling (`tools/generate_custom_data_universal.py`)
* **Size:** 5,000+ Examples (10× multiplier from Tier 2)
* **Purpose:** Production-level robustness or domain-specific adaptation (medical, coding, legal, etc.).
* **How it works:** Uses `v051_combined_665.json` as the seed pool, multiplying examples 10× with domain variation while preserving mathematical integrity of motivation weights.

**To run the 5k Generator:**
```bash
# Best quality (recommended)
export ANTHROPIC_API_KEY="sk-ant-..."
python tools/generate_custom_data_universal.py

# Or use Grok, OpenAI, or Gemini (script auto-detects)
```

---

## Repository Structure

```text
ei_framework_v051/
├── .gitattributes          — enforces LF line endings on all platforms
├── .gitignore              — excludes cache, venv, .env, generated 5000 dataset
├── LICENSE.md              — MIT license, Brian Scott 2025
├── README.md               — main project doc
├── ROADMAP.md              — version table and next milestone deliverables
├── __init__.py             — exposes EIFramework, EIConfig, HardWall, CORE_MOTIVATION, MOTIVATION_WEIGHTS
├── setup.py                — pip install -e . config
├── requirements.txt        — torch, transformers, peft, trl, accelerate, bitsandbytes, datasets, unsloth
├── trainer_wrapper.py      — core framework: CORE_MOTIVATION, MOTIVATION_WEIGHTS, EIConfig, HardWall, ScalarHeads, EIFramework
├── data/
│   ├── ei_starter_dataset.json       — 5 examples, Tier 1 unit test data only
│   └── v051_combined_665.json        — 665 examples, Tier 2 baseline for fine-tuning
└── tools/
    ├── generate_custom_data_universal.py  — Tier 3 data multiplier, 665→5000+, multi-provider API
    └── test_ei_framework.py               — validates Hard Wall logic and CORE_MOTIVATION integrity
```

---

## Current Status & Call for Collaborators

This framework is currently a **conceptual architecture**. The mathematical logic, scalar heads, and Hard Wall circuit breaker compile and pass local unit tests, but **I need the community's help to bring this to life on live models.** If you are a researcher, lab, or open-source developer, I am actively seeking collaboration in three areas:

1. **Live Model Training (LoRA/Fine-tuning):** Run training loops using `v051_combined_665.json` and report how the 55/25/15/5 motivation weights shift model behavior in practice.
2. **Dataset Verification:** Help review and refine the 665-item baseline into a human-verified Gold Standard dataset. Edge cases and boundary conditions especially need scrutiny.
3. **Adversarial Red-Teaming:** Try to break the framework. Find prompts that successfully manipulate the scalar heads to bypass the Hard Wall, and open an issue with your `risk_pressure` logs so we can patch vulnerabilities.
4. **v0.6 Architecture Input:** The training paradigm for v0.6 is an open question — SFT on a verified dataset vs. online RL using GRPO + a constitutional judge model (RULER/ART pattern). If you have experience with GRPO, process reward models, or constitutional AI, your input is especially needed. See ROADMAP.md for details.

We welcome all pull requests, issues, and discussions. Let's build a foundation for AI that is grounded in truthful understanding and sustainable flourishing, rather than simulated survival instincts.
