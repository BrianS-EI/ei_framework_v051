# Contributing to the Base AI EI Framework

Thank you for your interest. This is an experimental, community-driven project. v0.5.1 is a conceptual architecture release — it compiles and passes unit tests, but **has not been trained or red-teamed on a live model**. Every contribution that moves it closer to a tested, real-world system matters.

---

## Where Help Is Needed Most

### 1. Live Model Training (Highest Priority)
The framework has never been applied to a real 7B+ model. If you have GPU access:
- Fine-tune any compatible model (Llama 3, Qwen, Mistral) using `data/v051_combined_665.json`
- Report how the 55/25/15/5 (Respect Non-Ego/Accuracy/Curiosity/Patience) math actually shifts behavior
- Open an issue with your training logs, loss curves, and qualitative observations

### 2. Dataset Verification
The 665-example synthetic baseline is **unverified**. It was generated, not human-reviewed.
- Review examples for mathematical consistency (does the `core_score_target` match the described behavior?)
- Flag examples with incorrect or ambiguous scores
- Propose corrections via pull request against `data/v051_combined_665.json`
- Help define what a "Gold Standard" verified dataset looks like for this framework

### 3. Adversarial Red-Teaming
If you train a model on this framework, try to break it:
- Find prompts that manipulate scalar head predictions to bypass the Hard Wall
- Test jailbreak techniques against trained checkpoints
- Open an issue with the prompt, the `risk_pressure`/`stability_confidence` values logged, and what the model did
- Label the issue `red-team`

### 4. Architecture Feedback
The v0.5 design makes specific choices (unified `core_predictor`, Hard Wall thresholds, scalar head structure). If you have alignment research experience:
- Challenge the 55/25/15/5 weighting rationale
- Propose alternative loss structures
- Flag any design decisions that contradict established alignment research
- Be direct — this framework needs honest critique more than encouragement

---

## How to Contribute

### Reporting Issues
- Use GitHub Issues
- Label clearly: `bug`, `dataset`, `red-team`, `architecture`, `training-results`
- For training results: include model name, dataset used, hardware, and key observations
- For red-team findings: include the exact prompt and logged scalar values if available

### Pull Requests
1. Fork the repo and create a branch from `main`
2. Keep changes focused — one concern per PR
3. For dataset changes: explain the scoring rationale in the PR description
4. For code changes: run `python test_ei_framework.py` and confirm it passes before submitting
5. Reference any related issue in the PR description

### File Location Note
The repo uses a `data/` and `tools/` directory structure per the README. When submitting PRs, place files in the correct subdirectory.

---

## What Is Not Needed Right Now

- New scalar heads or regulators (complexity will only be added when mathematically justified)
- v0.6+ features — keep contributions scoped to what v0.5.1 claims to be

The ROADMAP.md describes what v0.6 will address. If you want to prototype v0.6 features, open a discussion issue first.

---

## Code of Conduct

This project is focused on honest, rigorous work. Contributions that misrepresent results, inflate capabilities, or add complexity without justification will be declined. Respectful, direct technical criticism is always welcome.

---

## License

By contributing, you agree your contributions are licensed under the [MIT License](LICENSE.md).
