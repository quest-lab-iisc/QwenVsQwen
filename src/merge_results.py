import pandas as pd
import os
import argparse

"""
1. What the script does:
   Consolidates benchmark results from different Qwen3 model sizes into a single file.
2. Dependencies:    - Script Before: quest-lab-iisc/QwenVsQwen/src/run_benchmarks_NT.py OR quest-lab-iisc/QwenVsQwen/src/run_benchmarks_CR.py
   - Input Files: quest-lab-iisc/QwenVsQwen/benchmarks/<benchmark_name>/qwen3_<model>_<benchmark_name>_NToutput.csv
   - Output: quest-lab-iisc/QwenVsQwen/benchmarks/<benchmark_name>/merged_<benchmark_name>_<mode>_verdicts.csv
3. How to run:
   python src/merge_results.py <benchmark_name> [--mode NT|CR] [--dir benchmarks]
"""

def merge_results(benchmark_name, mode, base_benchmarks_dir="benchmarks"):
    """
    Merges results from different Qwen3 models for a specific benchmark.
    
    Args:
        benchmark_name (str): Name of the benchmark (e.g., 'livecodebench', 'gpqa')
        mode (str): 'NT' (No Thinking) or 'CR' (Causal Reasoning)
        base_benchmarks_dir (str): Root directory where benchmark results are stored
    """
    benchmark_path = os.path.join(base_benchmarks_dir, benchmark_name)
    
    if not os.path.exists(benchmark_path):
        print(f"Error: Benchmark path {benchmark_path} does not exist.")
        return

    # Suffix matching logic from the run scripts
    suffix = "NToutput" if mode == "NT" else "CR_output"
    
    models = {
        '4b': f'qwen3_4b_{benchmark_name}_{suffix}.csv',
        '30b': f'qwen3_30b_{benchmark_name}_{suffix}.csv',
        '32b': f'qwen3_32b_{benchmark_name}_{suffix}.csv',
        '235b': f'qwen3_235b_{benchmark_name}_{suffix}.csv'
    }

    merged_df = None

    cols_to_read = [
        'id', 'verdict_single', 'verdict_consistency',
        'gen_1_prompt_tokens', 'gen_1_completion_tokens',
        'gen_2_prompt_tokens', 'gen_2_completion_tokens',
        'gen_3_prompt_tokens', 'gen_3_completion_tokens'
    ]

    for prefix, filename in models.items():
        filepath = os.path.join(benchmark_path, filename)
        
        if not os.path.exists(filepath):
            print(f"Warning: File {filepath} not found. Skipping {prefix}.")
            continue
            
        print(f"Reading {filepath}...")
        
        # Read necessary columns
        try:
            df = pd.read_csv(filepath, usecols=cols_to_read)
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            continue
        
        # Calculate new columns
        df['single_count'] = df['gen_1_prompt_tokens'] + df['gen_1_completion_tokens']
        df['triple_count'] = (
            df['gen_1_prompt_tokens'] + df['gen_1_completion_tokens'] +
            df['gen_2_prompt_tokens'] + df['gen_2_completion_tokens'] +
            df['gen_3_prompt_tokens'] + df['gen_3_completion_tokens']
        )
        
        # Keep only id and columns we want to merge
        cols_to_keep = [
            'id', 'verdict_single', 'verdict_consistency',
            'single_count', 'triple_count'
        ]
        df = df[cols_to_keep]

        # Rename columns with prefix
        rename_map = {col: f'{prefix}_{col}' for col in cols_to_keep if col != 'id'}
        df = df.rename(columns=rename_map)
        
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(merged_df, df, on='id', how='outer')

    if merged_df is not None:
        output_filename = f'merged_{benchmark_name}_{mode}_verdicts.csv'
        output_file = os.path.join(benchmark_path, output_filename)
        merged_df.to_csv(output_file, index=False)
        print(f"Successfully merged {mode} results for {benchmark_name} into {output_file}")
        print(f"Total rows: {len(merged_df)}")
    else:
        print("No results merged.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge benchmark results across model sizes.")
    parser.add_argument("benchmark", help="Benchmark name (e.g., livecodebench, gpqa, aime2024)")
    parser.add_argument("--mode", choices=["NT", "CR"], default="NT", help="NT (No Thinking) or CR (Causal Reasoning)")
    parser.add_argument("--dir", default="benchmarks", help="Base directory for benchmarks")
    
    args = parser.parse_args()
    merge_results(args.benchmark, args.mode, args.dir)
