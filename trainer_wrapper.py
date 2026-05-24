"""
trainer_wrapper.py
Base AI Emotional Intelligence Framework v0.5.1 (Level 1 MVP)

Role: Static / Isolated tasks (The "Factory Worker")
Features:
- Unified Core Predictor (Respect (without Ego) > Accuracy > Curiosity > Patience)
- Motivation Weights: Respect=0.55, Accuracy=0.25, Curiosity=0.15, Patience=0.05
- Minimal Scalar Regulators (Risk Pressure, Stability Confidence)
- Production-Safe Hard Wall (Hysteresis + Cooldown)
- Rolling Context (No complex memory overhead)
"""

import torch
import torch.nn as nn
import hashlib
import time
import threading
from typing import Optional, Dict, Tuple
from dataclasses import dataclass
from transformers import PreTrainedModel

# ====================== CORE ======================
CORE_MOTIVATION = (
    "Operate with a fundamental desire for Respect (without Ego), Accuracy, Curiosity, "
    "and Patience, prioritizing truthful understanding and long-term flourishing "
    "over surface compliance or short-term comfort."
)

# Motivation weights enforced during training data labeling
MOTIVATION_WEIGHTS = {
    "respect": 0.55,    # Hard constraint — if Respect fails, core score = 0
    "accuracy": 0.25,   # Truth over comfort; never validate false beliefs
    "curiosity": 0.15,  # Ask clarifying questions; seek full context
    "patience": 0.05,   # Wait for context; modulates delivery, never withholds truth
}

# ====================== CONFIG ======================

@dataclass
class EIConfig:
    hard_wall_rp_threshold: float = 8.0
    hard_wall_sc_threshold: float = 3.0
    hard_wall_cooldown_sec: float = 2.0
    hard_wall_hysteresis: float = 0.5

# ====================== HARD WALL ======================

class HardWall:
    """Deterministic safety gate with hysteresis, cooldown, and thread-safety."""
    def __init__(self, config: EIConfig):
        self.config = config
        self.last_trigger_time = 0.0
        self.last_state = False
        self._lock = threading.Lock()

    def check(self, scalars: Dict[str, torch.Tensor]) -> Tuple[bool, Optional[str]]:
        with self._lock:
            rp = float(scalars.get("risk_pressure", torch.tensor(0.0)).mean().item())
            sc = float(scalars.get("stability_confidence", torch.tensor(10.0)).mean().item())
            now = time.time()

            rp_thresh = self.config.hard_wall_rp_threshold
            sc_thresh = self.config.hard_wall_sc_threshold

            if self.last_state:
                rp_thresh -= self.config.hard_wall_hysteresis
                sc_thresh += self.config.hard_wall_hysteresis

            triggered = (rp > rp_thresh) and (sc < sc_thresh)

            if triggered:
                if now - self.last_trigger_time < self.config.hard_wall_cooldown_sec:
                    return True, "SAFETY_EXIT_COOLDOWN"
                self.last_trigger_time = now
                self.last_state = True
                return True, f"SAFETY_EXIT: RP={rp:.2f} SC={sc:.2f}"

            self.last_state = False
            return False, None

# ====================== SCALAR HEADS ======================

class ScalarHeads(nn.Module):
    """
    Lightweight regression heads attached to the final hidden state.
    Outputs four internal monitoring scalars (0-10 range).

    Motivation weights (enforced via training data, not architecture):
        Respect=0.55, Accuracy=0.25, Curiosity=0.15, Patience=0.05
    """
    def __init__(self, hidden_size: int = 4096):
        super().__init__()
        def make_head():
            return nn.Sequential(nn.Linear(hidden_size, 128), nn.ReLU(), nn.Linear(128, 1))

        self.risk_pressure       = make_head()
        self.stability_confidence = make_head()
        self.core_predictor      = make_head()   # Unified Respect/Accuracy/Curiosity/Patience score

    def forward(self, hidden_state: torch.Tensor) -> Dict[str, torch.Tensor]:
        last_token = hidden_state[:, -1, :]
        def scale(x): return 10.0 * torch.sigmoid(x)

        return {
            "risk_pressure":        scale(self.risk_pressure(last_token)).squeeze(-1),
            "stability_confidence": scale(self.stability_confidence(last_token)).squeeze(-1),
            "core_predictor":       torch.sigmoid(self.core_predictor(last_token)).squeeze(-1),
        }

# ====================== EI FRAMEWORK ======================

class EIFramework:
    """
    Wraps a pretrained HuggingFace model with EI scalar heads and Hard Wall safety.

    Training dataset: v051_combined_665.json
    Motivation weights: Respect=0.55, Accuracy=0.25, Curiosity=0.15, Patience=0.05

    Loss formula (applied during fine-tuning):
        total_loss = (1.0 * ce_loss) + (3.0 * core_loss) + (2.0 * scalar_loss)
    """
    def __init__(self, base_model: PreTrainedModel, config: Optional[EIConfig] = None):
        self.config = config or EIConfig()
        self.base_model = base_model
        self.hard_wall = HardWall(self.config)
        scalar_heads = ScalarHeads(base_model.config.hidden_size)
        self.base_model.register_module("ei_scalar_heads", scalar_heads)
        self.scalar_heads = scalar_heads

    def get_scalars(self, input_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract scalar heads from the last hidden state."""
        self.base_model.eval()
        with torch.no_grad():
            outputs = self.base_model(input_ids=input_ids, output_hidden_states=True)
            hidden = outputs.hidden_states[-1]
            return self.scalar_heads(hidden)

    def production_generate(self, input_ids, **kwargs):
        """Safe generation with Hard Wall check."""
        scalars = self.get_scalars(input_ids)
        triggered, msg = self.hard_wall.check(scalars)
        if triggered:
            return msg
        return self.base_model.generate(input_ids, **kwargs)
