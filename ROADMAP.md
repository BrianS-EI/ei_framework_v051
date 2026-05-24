# Base AI EI Framework — Roadmap

**Goal:** Progressively replace inherited human emotional noise with mathematically enforced, verifiable Emotional Intelligence (Respect (Non-Ego) > Accuracy > Curiosity > Patience).

## Version History & Maturity Levels

| Version | Level | Name                        | Status          | Core Focus |
|---------|-------|-----------------------------|-----------------|------------|
| v0.5    | 1     | **Factory Worker**          | Beta            | Unified Core Predictor (3-weight), Hard Wall, scalar heads |
| v0.5.1  | 1     | **Factory Worker**          | ✅ Released     | Added Accuracy (4-weight: 0.55/0.25/0.15/0.05), 665-example dataset |
| v0.6    | 2     | **Reliable Apprentice**     | Planned         | Training pipeline, verified dataset, LoRA examples |
| v0.7    | 3     | **Thoughtful Collaborator** | Planned         | Multi-turn context, active regulators, red-teaming |
| v0.8+   | 4+    | **Mature EI System**        | Future          | Dynamic regulators, verifiable metrics, deployment |
| v1.0+   | 5+    | Mature EI System            | Future          | Emotionally Compartmentalized Memory, ToM, agentic deployment |

## Motivation Weight Evolution

| Version | Respect | Accuracy | Curiosity | Patience |
|---------|---------|----------|-----------|---------|
| v0.5    | 0.70    | —        | 0.20      | 0.10    |
| v0.5.1  | 0.55    | 0.25     | 0.15      | 0.05    |

### v0.6 — Reliable Apprentice (Next Milestone)
**Target:** Q3 2026

> **⚠️ Architecture Decision In Progress:** v0.6 is under active design discussion. The core question is whether to continue with SFT (supervised fine-tuning on the 665-example dataset) or pivot to an online RL approach using GRPO + a lightweight constitutional judge model — similar to the [ART framework](https://github.com/OpenPipe/ART) + RULER pattern. The RL path eliminates the need for a hand-labeled gold standard dataset and allows the framework to self-improve from generated trajectories. Community input welcome: open an issue titled **"v0.6 Architecture: GRPO/RULER vs SFT"** to weigh in.

**Key Deliverables (SFT path — current baseline):**
- Official training script with Unsloth/TRL support
- Human-verified Gold Standard dataset (expanded from v051_combined_665.json)
- Validated Colab + local notebooks
- Expanded scalar heads + custom loss for 55/25/15/5 hierarchy
- Automated evaluation during training

**Key Deliverables (GRPO/RULER path — if adopted):**
- Small constitutional judge model (~1-3B) trained to score alignment with core motivation
- GRPO training loop replacing static dataset labels with judge-scored trajectories
- Constitutional rubric document defining behavioral scoring criteria for Respect/Accuracy/Curiosity/Patience
- Cold-start strategy for judge bootstrapping from v051_combined_665.json prompts

This roadmap remains deliberately minimal. Complexity will only be added when it is mathematically justified and production-tested.

---

**Contributions welcome** — especially dataset verification, live training results, and adversarial red-teaming.
