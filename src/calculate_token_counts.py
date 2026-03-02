import pandas as pd
from transformers import AutoTokenizer
import os

"""
1. What the script does:
   Calculates token counts for model responses using a proxy tokenizer.
2. Dependencies:
   - Input: quest-lab-iisc/QwenVsQwen/qwen_gsm8k_output_incorrect.csv
   - Output: quest-lab-iisc/QwenVsQwen/qwen_gsm8k_output_incorrect_with_tokens.csv
3. How to run:
   python src/calculate_token_counts.py
"""

def main():
    file_path = "qwen_gsm8k_output_incorrect.csv"
    if not os.path.exists(file_path):
        # Try finding it in parent directory or absolute path if needed
        if os.path.exists(os.path.join("..", file_path)):
            file_path = os.path.join("..", file_path)
        else:
             print(f"File not found: {file_path}")
             # valid path based on user context
             file_path = "/Users/silvester/Documents/Development/Experiments/TalkingYak/keywords/qwen_gsm8k_output_incorrect.csv"
    
    print(f"Reading {file_path}...")
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return
    
    # Use Qwen's tokenizer
    # Qwen3 not found on HF public hub yet, using Qwen2.5 which uses the same tokenizer
    model_name = "Qwen/Qwen2.5-32B-Instruct" 
    print(f"Loading tokenizer for {model_name} (using as proxy for Qwen3)...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    def get_token_count(text):
        if pd.isna(text):
            return 0
        return len(tokenizer.encode(str(text), add_special_tokens=False))

    print("Calculating token counts...")
    
    # Ensure columns exist
    if 'qwen3_32b_response' not in df.columns or 'qwen3_8b_response' not in df.columns:
        print("Error: Required columns 'qwen3_32b_response' or 'qwen3_8b_response' not found.")
        print(f"Available columns: {df.columns.tolist()}")
        return

    # Calculate for each row
    df['token_count'] = df.apply(
        lambda row: get_token_count(row.get('qwen3_32b_response', '')) + 
                    get_token_count(row.get('qwen3_8b_response', '')), 
        axis=1
    )
    
    output_file = "qwen_gsm8k_output_incorrect_with_tokens.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved updated CSV with token_count to {output_file}")
    
    # Also verify a few
    print("Sample of first 5 token counts:")
    print(df[['qwen3_32b_response', 'qwen3_8b_response', 'token_count']].head())

if __name__ == "__main__":
    main()
