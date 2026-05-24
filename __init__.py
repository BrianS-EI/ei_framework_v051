"""
ai_ei_framework v0.5.1
Base Level 1 MVP. Unified Core Predictor and Hard Wall safety circuit breaker.
Motivation weights: Respect=0.55, Accuracy=0.25, Curiosity=0.15, Patience=0.05
Training dataset: v051_combined_665.json (665 labeled examples)
"""
from .trainer_wrapper import EIFramework, EIConfig, HardWall, CORE_MOTIVATION, MOTIVATION_WEIGHTS

__version__ = "0.5.1"
__author__ = "Brian Scott"

__all__ = [
    "EIFramework",
    "EIConfig",
    "HardWall",
    "CORE_MOTIVATION",
    "MOTIVATION_WEIGHTS",
]
