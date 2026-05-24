# ============================================================
# COLAB / GPU USERS — READ BEFORE INSTALLING
# ============================================================
# DO NOT run: pip install -r requirements.txt on Colab
# Colab pre-installs a CUDA-matched torch. Overwriting it
# breaks GPU binding (common "CUDA not available" error).
#
# Run this instead on Colab:
#   pip install transformers peft trl accelerate bitsandbytes datasets unsloth
#
# torch and torchvision are intentionally excluded below.
# ============================================================

# Fine-tuning stack (recommended for next version)
peft>=0.13.0
trl>=0.11.0
accelerate>=1.0.0
bitsandbytes>=0.45.0
datasets>=3.0.0
# Optional but highly recommended for Colab
unsloth>=2025.3  # 2× faster + lower VRAM on T4/A100
