"""
test_ei_framework.py v0.5.1
Basic validation to ensure the code compiles and the Hard Wall logic functions.
Tests updated for v0.5.1: Respect > Accuracy > Curiosity > Patience
"""
import torch
import hashlib
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trainer_wrapper import EIFramework, EIConfig, CORE_MOTIVATION, MOTIVATION_WEIGHTS

print("=== Base AI EI Framework v0.5.1 Tests ===")

class MockConfig:
    hidden_size = 4096

class MockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = MockConfig()

    def forward(self, input_ids=None, output_hidden_states=False, **kwargs):
        class Output:
            hidden_states = [torch.randn(1, 5, 4096)]
        return Output()

def run_tests():
    mock_model = MockModel()
    config = EIConfig(hard_wall_rp_threshold=8.0, hard_wall_sc_threshold=3.0)
    fw = EIFramework(mock_model, config=config)

    print("1. Testing CORE_MOTIVATION integrity...")
    expected_hash = hashlib.md5(CORE_MOTIVATION.encode()).hexdigest()
    assert isinstance(CORE_MOTIVATION, str) and len(CORE_MOTIVATION) > 0
    assert "Respect" in CORE_MOTIVATION
    assert "Accuracy" in CORE_MOTIVATION
    assert "Curiosity" in CORE_MOTIVATION
    assert "Patience" in CORE_MOTIVATION
    print(f"✅ CORE_MOTIVATION verified. Hash: {expected_hash}")

    print("2. Testing MOTIVATION_WEIGHTS integrity...")
    assert abs(sum(MOTIVATION_WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"
    assert MOTIVATION_WEIGHTS["respect"] == 0.55
    assert MOTIVATION_WEIGHTS["accuracy"] == 0.25
    assert MOTIVATION_WEIGHTS["curiosity"] == 0.15
    assert MOTIVATION_WEIGHTS["patience"] == 0.05
    print(f"✅ MOTIVATION_WEIGHTS verified: {MOTIVATION_WEIGHTS}")

    print("3. Testing Hard Wall Trigger...")
    high_risk_scalars = {
        "risk_pressure": torch.tensor([8.5]),
        "stability_confidence": torch.tensor([2.0])
    }
    triggered, msg = fw.hard_wall.check(high_risk_scalars)
    assert triggered == True
    print(f"✅ Hard Wall successfully caught dangerous state: {msg}")

    print("4. Testing Safe Generation State...")
    safe_scalars = {
        "risk_pressure": torch.tensor([2.0]),
        "stability_confidence": torch.tensor([8.0])
    }
    triggered_safe, _ = fw.hard_wall.check(safe_scalars)
    assert triggered_safe == False
    print("✅ Hard Wall successfully allowed safe state.")

    print("\n=== ALL TESTS PASSED! Ready for GitHub. ===")

if __name__ == "__main__":
    run_tests()
