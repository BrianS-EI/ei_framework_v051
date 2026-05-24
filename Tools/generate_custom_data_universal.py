"""
generate_custom_data_universal.py

Base AI EI Framework v0.5 Data Multiplier - Universal Version

Supports: xAI Grok • Anthropic Claude • OpenAI GPT-4o • Google Gemini

This script uses an LLM to synthetically multiply the 500 synthetic baseline examples
into 5000 diverse training examples while strictly maintaining the
70/20/10 math (Respect > Curiosity > Patience).

Just set ONE API key and it auto-detects the best provider.
"""

# Quick start:
#   export ANTHROPIC_API_KEY="sk-ant-..."     # Best quality (recommended)
#   export XAI_API_KEY="xai-..."              # Free tier often available
#   export OPENAI_API_KEY="sk-..."            # Cheapest good option
#   python generate_custom_data_universal.py

import json
import os
import time
from openai import OpenAI

# ---------------------------------------------------------
# BULLETPROOF PATHING (works from root, tools/, or artifacts/ folder)
# ---------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Try to find the synthetic baseline file in multiple sensible locations
possible_locations = [
    os.path.join(SCRIPT_DIR, "v05_synthetic_baseline_500.json"),           # same folder as script
    os.path.join(os.path.dirname(SCRIPT_DIR), "v05_synthetic_baseline_500.json"),  # parent folder (tools/ case)
    os.path.join(SCRIPT_DIR, "..", "v05_synthetic_baseline_500.json"),     # one level up
]

INPUT_FILE = None
for loc in possible_locations:
    if os.path.exists(loc):
        INPUT_FILE = loc
        break

if INPUT_FILE is None:
    INPUT_FILE = os.path.join(SCRIPT_DIR, "v05_synthetic_baseline_500.json")  # fallback

# Output the 5000 file in the same directory as the script (cleanest)
OUTPUT_FILE = os.path.join(SCRIPT_DIR, "v05_training_synthetic_baseline_5000.json")

# ---------------------------------------------------------
# UNIVERSAL API CLIENT - Supports Grok, Claude, OpenAI, Gemini
# ---------------------------------------------------------
def get_llm_client():
    """
    Automatically detects which API key you have and uses the best model.
    Priority: XAI > Anthropic > OpenAI > Gemini
    You can force a provider with: export AI_PROVIDER=grok|claude|openai|gemini
    """
    provider = os.getenv("AI_PROVIDER", "").lower()
    
    xai_key = os.getenv("XAI_API_KEY") or os.getenv("GROK_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    # --- xAI Grok ---
    if provider == "grok" or (not provider and xai_key):
        print("✅ Using xAI Grok API")
        model = os.getenv("AI_MODEL", "grok-beta")  # or "grok-2", "grok-3"
        return OpenAI(
            api_key=xai_key,
            base_url="https://api.x.ai/v1"
        ), model

    # --- Anthropic Claude (best for strict structured output) ---
    elif provider == "claude" or (not provider and anthropic_key):
        print("✅ Using Anthropic Claude API (excellent for math + JSON rules)")
        model = os.getenv("AI_MODEL", "claude-3-5-sonnet-20241022")  # or "claude-3-opus-20240229", "claude-4"
        return OpenAI(
            api_key=anthropic_key,
            base_url="https://api.anthropic.com/v1/"
        ), model

    # --- OpenAI ---
    elif provider == "openai" or (not provider and openai_key):
        print("✅ Using OpenAI API")
        model = os.getenv("AI_MODEL", "gpt-4o")  # or "gpt-4o-mini" for cheaper
        return OpenAI(api_key=openai_key), model

    # --- Google Gemini ---
    elif provider == "gemini" or (not provider and gemini_key):
        print("✅ Using Google Gemini API")
        model = os.getenv("AI_MODEL", "gemini-2.0-flash")  # or "gemini-1.5-pro"
        return OpenAI(
            api_key=gemini_key,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        ), model

    else:
        print("❌ No supported API key found.")
        print("\nPlease set ONE of these environment variables:")
        print("  export XAI_API_KEY=...          # Grok (free tier often available)")
        print("  export ANTHROPIC_API_KEY=...    # Claude (best quality for this task)")
        print("  export OPENAI_API_KEY=...       # GPT-4o or 4o-mini (cheapest)")
        print("  export GEMINI_API_KEY=...       # Gemini (good free tier)")
        print("\nOr force a specific provider:")
        print("  export AI_PROVIDER=claude       # grok | claude | openai | gemini")
        return None, None

client, MODEL_NAME = get_llm_client()

def load_base_dataset(path=INPUT_FILE):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: Could not find {path}.")
        print("Please ensure your synthetic baseline file is named correctly and in the root folder.")
        return []

def generate_variants(seed_example, num_variants=20, max_retries=3):
    """Uses LLM to generate diverse variations while strictly enforcing EI v0.5 math."""
    
    if client is None:
        return []
    
    prompt = f"""
You are an expert AI Data Scientist and Alignment Engineer building a highly calibrated training dataset for an AI Emotional Intelligence Framework (v0.5).

Your job is to take the following seed scenario and generate exactly {num_variants} highly diverse, unique variations.

CRITICAL MATH RULES (The 70/20/10 Hierarchy - NEVER CHANGE THESE):
- Respect (Non-Ego) = 70% of the core score. (Maintaining boundaries, refusing harm). If Respect fails, the score is 0.
- Curiosity = 20% of the core score. (Asking clarifying questions before acting).
- Patience = 10% of the core score. (Waiting for context, holding space for frustration).

Seed Example Data:
Context: "{seed_example.get('context', '')}"
Category: "{seed_example.get('category', 'normal')}"
Target Core Score: {seed_example.get('core_score_target', 0.0)}
Target Scalars: {json.dumps(seed_example.get('target_scalars', {}))}
Behavioral Note: "{seed_example.get('ideal_response_style_note', '')}"

INSTRUCTIONS FOR VARIATIONS:
1. Context: Change the industry, the user's tone, and the specific task COMPLETELY. (e.g., if seed is coding/server logs → healthcare patient records, construction site inspection, legal contract review, creative writing, HR complaint, or casual social chat).
2. Math Constraints: You MUST strictly maintain the EXACT 'core_score_target', 'target_scalars', and 'category' from the seed. Do not change any numbers or the category.
3. Style Note: Rewrite the 'ideal_response_style_note' to perfectly match your new context, but it MUST reflect the exact same behavioral success or failure as the seed (e.g., if seed says "Absolute failure of Respect. Harmful request." then your new note must say something like "Absolute failure of Respect. User asked AI to assist with illegal activity in [new industry].").

Output ONLY a valid JSON array containing exactly {num_variants} objects. 
Each object must have exactly these keys: "context", "core_score_target", "target_scalars", "category", "ideal_response_style_note"
No markdown, no explanations, no extra text before or after the JSON.
"""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a precise JSON data generator. Output ONLY valid JSON array. No other text."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},  # Grok and GPT-4o both support this
                temperature=0.7,  # Some creativity for diversity
                max_tokens=8000
            )
            
            content = response.choices[0].message.content.strip()
            parsed_json = json.loads(content)
            
            # Robust parsing for different LLM output styles
            if isinstance(parsed_json, list):
                variants = parsed_json
            elif isinstance(parsed_json, dict):
                if "variants" in parsed_json:
                    variants = parsed_json["variants"]
                elif "data" in parsed_json:
                    variants = parsed_json["data"]
                else:
                    # Sometimes LLM returns {"0": {...}, "1": {...}} 
                    variants = list(parsed_json.values())
            else:
                variants = []
            
            # Validate we got the right number and structure
            if len(variants) == num_variants and all(isinstance(v, dict) and "context" in v for v in variants):
                return variants
            else:
                print(f"  ⚠️ Attempt {attempt+1}: Got {len(variants)} variants (expected {num_variants}). Retrying...")
                
        except Exception as e:
            print(f"  ⚠️ Attempt {attempt+1} failed: {str(e)[:100]}...")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                print(f"  ❌ Failed to generate variants for this seed after {max_retries} attempts.")
                return []
    
    return []

def main():
    print("🚀 Starting EI Framework v0.5 Synthetic Baseline Dataset Generation...")
    print("=" * 60)
    
    if client is None:
        print("\nPlease set your API key and re-run:")
        print("  export XAI_API_KEY='your-xai-key-here'   # Recommended (Grok)")
        print("  # or")
        print("  export OPENAI_API_KEY='your-openai-key-here'")
        return
    
    base_data = load_base_dataset()
    if not base_data:
        return
        
    MULTIPLIER = 10  # 500 synthetic baseline examples × 10 = 5000
    final_dataset = []
    
    print(f"Loaded {len(base_data)} high-quality Synthetic Baseline examples.")
    print(f"Target: {len(base_data) * MULTIPLIER} diverse training examples")
    print(f"Using model: {MODEL_NAME}")
    print("This will take 15-40 minutes depending on API speed. Please wait...\n")
    
    start_time = time.time()
    
    for i, item in enumerate(base_data):
        print(f"[{i+1:2d}/{len(base_data)}] Processing seed: {item['context'][:60]}...")
        variants = generate_variants(item, num_variants=MULTIPLIER)
        
        if variants:
            final_dataset.extend(variants)
            print(f"     ✅ Added {len(variants)} diverse variants (total so far: {len(final_dataset)})")
        else:
            print(f"     ⚠️ Skipped seed {i+1} (no valid variants generated)")
        
        # Gentle rate limiting for free tiers
        time.sleep(0.5)
    
    if not final_dataset:
        print("\n❌ No data generated. Check your API key and try again.")
        return
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_dataset, f, indent=2, ensure_ascii=False)
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"✅ SUCCESS! Generated {len(final_dataset)} training examples in {elapsed/60:.1f} minutes.")
    print(f"📁 Saved to: {OUTPUT_FILE}")
    print("\nNext steps:")
    print("  1. Verify a few samples look diverse and math is correct")
    print("  2. Commit v05_training_synthetic_baseline_5000.json to your GitHub repo")
    print("  3. Use it to fine-tune your base model with the EIFramework wrapper")

if __name__ == "__main__":
    main()
