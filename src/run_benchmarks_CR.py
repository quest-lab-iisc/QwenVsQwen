import os
import argparse
import pandas as pd
from datasets import load_dataset
import time
from dotenv import load_dotenv
from openai import OpenAI
import re
from typing import List, Dict, Optional
import itertools
import datasets
datasets.utils.logging.disable_progress_bar()

VERSION = '0.1.0'

"""
1. What the script does:
   Advanced benchmarking script for Qwen3 models using Causal Reasoning (CR).
2. Dependencies:
   - Environment: quest-lab-iisc/QwenVsQwen/.env
   - Input (Optional): quest-lab-iisc/QwenVsQwen/benchmarks/livecodebench/data.jsonl
   - Script Before: None
   - Output: quest-lab-iisc/QwenVsQwen/benchmarks/<benchmark_name>/qwen3_<model>_<benchmark_name>_CR_output.csv
3. How to run:
   python src/run_benchmarks_CR.py [--livecodebench] [--aider] [--swe] [--bfcl] [--gpqa] [--aime2024] [--limit <number>]
"""

# Load environment variables
# Search in parent directory as well if run from src/
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

# Model Definitions
DEFAULT_PROVIDER = 'novita'  # Change to 'vllm' to run locally

MODELS = {
    'qwen3_4b': {'id': 'qwen/qwen3-4b-fp8', 'provider': DEFAULT_PROVIDER},
    'qwen3_30b': {'id': 'qwen/qwen3-30b-a3b-fp8', 'provider': DEFAULT_PROVIDER},
    'qwen3_32b': {'id': 'qwen/qwen3-32b-fp8', 'provider': DEFAULT_PROVIDER},
    'qwen3_235b': {'id': 'qwen/qwen3-235b-a22b-instruct-2507', 'provider': DEFAULT_PROVIDER},
}

JUDGE_CONFIG = {'id': 'qwen/qwen3-max', 'provider': 'novita'}
THINKING_CONFIG = {'id': 'qwen/qwen3-max', 'provider': 'novita'}
JUDGE_PROMPT_SUFFIX = " \\no_think"

class QwenInference:
    def __init__(self):
        novita_key = os.getenv('NOVITA_API_KEY')
        
        self.novita_client = None
        if novita_key:
            self.novita_client = OpenAI(
                api_key=novita_key,
                base_url="https://api.novita.ai/openai"
            )
        
        self.vllm_client = OpenAI(
            api_key=os.getenv('VLLM_API_KEY', 'EMPTY'),
            base_url=os.getenv('VLLM_BASE_URL', 'http://localhost:8000/v1')
        )
        self.judge_config = JUDGE_CONFIG
        self.thinking_config = THINKING_CONFIG

    def generate_response(self, model_id: str, prompt: str, max_tokens: int = 2048, temperature: float = 0.7, provider: str = 'novita') -> Dict:
        # print(f"   [API Request] model: {model_id} via {provider}...") # Debug line
        
        if provider == 'novita':
            if not self.novita_client:
                raise ValueError("NOVITA_API_KEY is not set but requested for Novita provider.")
            client = self.novita_client
        else:
            client = self.vllm_client
        
        # Ensure suffix is present
        if not prompt.rstrip().endswith(JUDGE_PROMPT_SUFFIX.strip()):
            prompt = prompt.rstrip() + JUDGE_PROMPT_SUFFIX

        attempt = 1
        while True:
            try:
                response = client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                
                content = response.choices[0].message.content
                usage = response.usage
                return {
                    'content': content,
                    'prompt_tokens': usage.prompt_tokens if usage else 0,
                    'completion_tokens': usage.completion_tokens if usage else 0
                }
            except Exception as e:
                print(f"Error {model_id} (Attempt {attempt}): {e}. Retrying in 10s...")
                time.sleep(10)
                attempt += 1

    def generate_thinking_steps(self, question: str) -> Dict:
        """Generate causal reasoning steps without answering the question."""
        prompt = f"""Given the following question, create a structured list of reasoning steps with a causal structure. 
Do NOT answer the question or imply the answer. Only outline the steps needed to approach this problem.

Question: {question}

Provide steps in this format (under 150 words total):
1. We need to do A because...
2. Step A helps us with B, C, D because...
3. Step A is not relevant to E and F because...

Focus on the logical dependencies and causal relationships between steps."""
        
        return self.generate_response(
            self.thinking_config['id'], 
            prompt, 
            max_tokens=300, 
            temperature=0.7, 
            provider=self.thinking_config['provider']
        )

    def verify_response(self, question: str, model_output: str, ground_truth: str) -> Dict:
        if ground_truth and ground_truth.strip():
            prompt = f"""
            Compare the model's response with the correct answer.
            
            Question: {question}
            Model Response: {model_output}
            Correct Answer: {ground_truth}
            
            Is the model's response correct? Reply with either "\\boxed{{CORRECT}}" or "\\boxed{{INCORRECT}}".
            Do not provide reasoning, just the verdict.
            """
        else:
            prompt = f"""
            Verify if the model's response correctly answers the question.
            
            Question: {question}
            Model Response: {model_output}
            
            Is the model's response correct? Reply with either "\\boxed{{CORRECT}}" or "\\boxed{{INCORRECT}}".
            Do not provide reasoning, just the verdict.
            """
        return self.generate_response(
            self.judge_config['id'], 
            prompt, 
            max_tokens=100, 
            temperature=0.0, 
            provider=self.judge_config['provider']
        )

    def verify_self_consistency(self, question: str, responses: List[str], ground_truth: str) -> Dict:
        r1, r2, r3 = responses
        prompt = f"""
        Compare these three model responses with the correct answer.

        Question: {question}
        Correct Answer: {ground_truth}

        Response 1: {r1}
        Response 2: {r2}
        Response 3: {r3}

        Your task:
        1. Determine if there is a majority response (at least 2 responses that are functionally the same).
        2. If there is a majority, identify it and compare it with the Correct Answer.
        3. If the majority response is correct, reply with "\\boxed{{CORRECT}}".
        4. If the majority response is incorrect, reply with "\\boxed{{INCORRECT}}".
        5. If all three responses are different (no majority), reply with "\\boxed{{INCORRECT}}".

        Do not provide reasoning, just the verdict.
        """
        return self.generate_response(
            self.judge_config['id'], 
            prompt, 
            max_tokens=100, 
            temperature=0.0, 
            provider=self.judge_config['provider']
        )

class Benchmark:
    def __init__(self, name: str, output_dir: str):
        self.name = name
        self.output_dir = os.path.join(output_dir, name)
        os.makedirs(self.output_dir, exist_ok=True)
        self.inference = QwenInference()

    def load_data(self):
        raise NotImplementedError

    def run(self, model_name: str, model_config: Dict, data, limit: Optional[int] = None):
        print(f"--- Running {self.name} for {model_name} ---")
        
        model_id = model_config['id']
        provider = model_config['provider']
        
        output_file = os.path.join(self.output_dir, f"{model_name}_{self.name}_CR_output.csv")
        
        # Load existing if available to resume
        processed_ids = set()
        results = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        if os.path.exists(output_file):
            try:
                existing_df = pd.read_csv(output_file)
                if 'id' in existing_df.columns:
                    processed_ids = set(existing_df['id'].astype(str))
                results = existing_df.to_dict('records')
                
                # Accumulate existing tokens using the granular columns
                token_cols = [
                    'thinking_prompt_tokens', 'thinking_completion_tokens',
                    'gen_1_prompt_tokens', 'gen_1_completion_tokens',
                    'gen_2_prompt_tokens', 'gen_2_completion_tokens',
                    'gen_3_prompt_tokens', 'gen_3_completion_tokens',
                    'judge_single_prompt_tokens', 'judge_single_completion_tokens',
                    'judge_consistency_prompt_tokens', 'judge_consistency_completion_tokens'
                ]
                for col in token_cols:
                    if col in existing_df.columns:
                        if 'prompt' in col:
                            total_prompt_tokens += int(existing_df[col].sum())
                        else:
                            total_completion_tokens += int(existing_df[col].sum())

                print(f"Resuming: {len(processed_ids)} already processed. Tokens so far: {total_prompt_tokens + total_completion_tokens}")
            except Exception as e:
                print(f"Could not load existing file: {e}. Starting fresh.")

        if processed_ids:
            print(f"   Fast-forwarding to item {len(processed_ids) + 1}...")
            if hasattr(data, 'skip'):
                data = data.skip(len(processed_ids))
            else:
                data = itertools.islice(data, len(processed_ids), None)

        if limit:
            data = itertools.islice(data, limit)

        for i, item in enumerate(data):
            # Calculate actual index starting from the resume point
            current_idx = i + len(processed_ids)
            
            # Safe ID extraction
            item_id = str(item.get('id', item.get('task_id', item.get('question_id', item.get('instance_id', f'item_{current_idx}')))))
            
            print(f"[{self.name}][{model_name}] Processing item {item_id} (Task {current_idx + 1})...")

            base_prompt = self.format_prompt(item)
            ground_truth = str(item.get('target', item.get('solution', item.get('canonical_solution', ''))))

            # Generate thinking steps first
            print(f"   [{model_name}] Generating thinking steps...")
            thinking_result = self.inference.generate_thinking_steps(base_prompt)
            thinking_steps = thinking_result['content']
            
            # Wrap thinking steps in <think> tags
            thinking_wrapped = f"<think>\n{thinking_steps}\n</think>"
            
            # Create the full prompt: Question first, then thinking steps
            # The \no_think suffix will be added automatically by generate_response
            full_prompt = f"{base_prompt}\n\n{thinking_wrapped}"
            
            print(f"   [{model_name}] Thinking steps generated. Now generating responses...")

            # 1. Generate and verify first response
            print(f"   [{model_name}] Sample 1/3 (Single Check)...")
            gen_1 = self.inference.generate_response(model_id, full_prompt, provider=provider)
            res_1 = gen_1['content']
            
            judge_1 = self.inference.verify_response(base_prompt, res_1, ground_truth)
            verdict_single = judge_1['content']
            print(f"      [{model_name}] Single Verdict: {verdict_single.strip()}")

            # 2. Generate remaining samples for self-consistency
            print(f"   [{model_name}] Sample 2/3...")
            gen_2 = self.inference.generate_response(model_id, full_prompt, provider=provider)
            res_2 = gen_2['content']

            print(f"   [{model_name}] Sample 3/3...")
            gen_3 = self.inference.generate_response(model_id, full_prompt, provider=provider)
            res_3 = gen_3['content']

            # 3. Verify Self-Consistency
            judge_cons = self.inference.verify_self_consistency(base_prompt, [res_1, res_2, res_3], ground_truth)
            verdict_consistency = judge_cons['content']
            print(f"      [{model_name}] Consistency Verdict: {verdict_consistency.strip()}")

            # Usage tracking
            current_item_tokens = (
                thinking_result['prompt_tokens'] + thinking_result['completion_tokens'] +
                gen_1['prompt_tokens'] + gen_1['completion_tokens'] +
                gen_2['prompt_tokens'] + gen_2['completion_tokens'] +
                gen_3['prompt_tokens'] + gen_3['completion_tokens'] +
                judge_1['prompt_tokens'] + judge_1['completion_tokens'] +
                judge_cons['prompt_tokens'] + judge_cons['completion_tokens']
            )
            total_prompt_tokens += (
                thinking_result['prompt_tokens'] +
                gen_1['prompt_tokens'] + gen_2['prompt_tokens'] + gen_3['prompt_tokens'] + 
                judge_1['prompt_tokens'] + judge_cons['prompt_tokens']
            )
            total_completion_tokens += (
                thinking_result['completion_tokens'] +
                gen_1['completion_tokens'] + gen_2['completion_tokens'] + gen_3['completion_tokens'] + 
                judge_1['completion_tokens'] + judge_cons['completion_tokens']
            )

            result = {
                'id': item_id,
                'base_prompt': base_prompt,
                'thinking_steps': thinking_steps,
                'full_prompt': full_prompt,
                'ground_truth': ground_truth,
                'response_1': res_1,
                'response_2': res_2,
                'response_3': res_3,
                'verdict_single': verdict_single,
                'verdict_consistency': verdict_consistency,
                'model': model_name,
                # Granular Usage
                'thinking_prompt_tokens': thinking_result['prompt_tokens'],
                'thinking_completion_tokens': thinking_result['completion_tokens'],
                'gen_1_prompt_tokens': gen_1['prompt_tokens'],
                'gen_1_completion_tokens': gen_1['completion_tokens'],
                'gen_2_prompt_tokens': gen_2['prompt_tokens'],
                'gen_2_completion_tokens': gen_2['completion_tokens'],
                'gen_3_prompt_tokens': gen_3['prompt_tokens'],
                'gen_3_completion_tokens': gen_3['completion_tokens'],
                'judge_single_prompt_tokens': judge_1['prompt_tokens'],
                'judge_single_completion_tokens': judge_1['completion_tokens'],
                'judge_consistency_prompt_tokens': judge_cons['prompt_tokens'],
                'judge_consistency_completion_tokens': judge_cons['completion_tokens'],
                'total_item_tokens': current_item_tokens
            }
            results.append(result)
            
            # Print status
            current_total = total_prompt_tokens + total_completion_tokens
            print(f"   Item Tokens: {current_item_tokens} | Run Total Tokens: {current_total}")
            
            # Save incrementally
            pd.DataFrame(results).to_csv(output_file, index=False)
            
        print(f"Finished {self.name} for {model_name}. Final Tokens: {total_prompt_tokens + total_completion_tokens}. Saved to {output_file}\n")

    def format_prompt(self, item) -> str:
        raise NotImplementedError

class LiveCodeBench(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("livecodebench", output_dir)

    def load_data(self):
        local_path = os.path.join(self.output_dir, "data.jsonl")
        if os.path.exists(local_path):
            print(f"Loading Live CodeBench from local file: {local_path}...")
            import json
            data = []
            with open(local_path, 'r') as f:
                for i, line in enumerate(f):
                    if line.strip():
                        try:
                            data.append(json.loads(line))
                        except Exception as e:
                            print(f"   [Warning] Skipping corrupted line {i+1} in data.jsonl: {e}")
            return data
            
        print("Loading Live CodeBench Lite (Direct JSON streaming)...")
        # Direct URLs to bypass HF script discovery logic
        lite_url = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test.jsonl"
        full_url = "https://huggingface.co/datasets/livecodebench/code_generation/resolve/main/test.jsonl"
        
        try:
            return load_dataset("json", data_files=lite_url, split="train", streaming=True)
        except Exception as e:
            print(f"Failed to load Lite: {e}. Trying full dataset...")
            return load_dataset("json", data_files=full_url, split="train", streaming=True)

    def format_prompt(self, item) -> str:
        content = item.get('question_content', item.get('content', ''))
        return f"Solve this coding task:\n\n{content}"

class AiderPolyglot(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("aider_polyglot", output_dir)

    def load_data(self):
         print("Loading Polyglot Proxy (HumanEvalPack) (streaming)...")
         # Aider Polyglot is effectively Exercism-based. HumanEvalPack is a good proxy.
         return load_dataset("bigcode/humanevalpack", "python", split="test", streaming=True, trust_remote_code=True)

    def format_prompt(self, item) -> str:
        return f"Complete the following code block:\n\n{item['prompt']}"

class SWEBench(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("swe_bench", output_dir)

    def load_data(self):
        print("Loading SWEBench Lite (streaming)...")
        try:
            return load_dataset("princeton-nlp/SWE-bench_Lite", split="test", streaming=True, trust_remote_code=True)
        except:
             return load_dataset("princeton-nlp/SWE-bench", split="test", streaming=True, trust_remote_code=True)

    def format_prompt(self, item) -> str:
        return f"Issue: {item['problem_statement']}\n\nProvide the code fix."

class BFCL(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("bfcl", output_dir)

    def load_data(self):
        print("Loading BFCL (streaming)...")
        return load_dataset("gorilla-llm/Berkeley-Function-Calling-Leaderboard", split="test", streaming=True, trust_remote_code=True)

    def format_prompt(self, item) -> str:
        q = item.get('question', '')
        fns = item.get('function', '')
        return f"Functions available: {fns}\n\nQuestion: {q}"

class GPQA(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("gpqa", output_dir)

    def load_data(self):
        print("Loading GPQA Diamond (streaming)...")
        return load_dataset("fingertap/GPQA-Diamond", split="test", streaming=True)

    def format_prompt(self, item) -> str:
        return f"Solve this multiple-choice question:\n\n{item['question']}"

class AIME2024(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("aime2024", output_dir)

    def load_data(self):
        print("Loading AIME 2024 (streaming)...")
        return load_dataset("HuggingFaceH4/aime_2024", split="train", streaming=True)

    def format_prompt(self, item) -> str:
        return f"Solve this AIME math problem:\n\n{item['problem']}"

def main():
    parser = argparse.ArgumentParser(description="Benchmarking Qwen3 models with thinking steps (Causal Reasoning).")
    parser.add_argument("--livecodebench", action="store_true")
    parser.add_argument("--aider", action="store_true")
    parser.add_argument("--swe", action="store_true")
    parser.add_argument("--bfcl", action="store_true")
    parser.add_argument("--gpqa", action="store_true")
    parser.add_argument("--aime2024", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    
    args = parser.parse_args()
    
    selected_benchmarks = []
    if args.livecodebench: selected_benchmarks.append(LiveCodeBench())
    if args.aider: selected_benchmarks.append(AiderPolyglot())
    if args.swe: selected_benchmarks.append(SWEBench())
    if args.bfcl: selected_benchmarks.append(BFCL())
    if args.gpqa: selected_benchmarks.append(GPQA())
    if args.aime2024: selected_benchmarks.append(AIME2024())
    
    if not selected_benchmarks:
        print("Use flags like --livecodebench, --aider, --swe, --bfcl, --gpqa, --aime2024")
        return

    import concurrent.futures

    for benchmark in selected_benchmarks:
        print(f"\n>>> Loading data for {benchmark.name}...")
        data = list(benchmark.load_data())
        print(f">>> Data loaded. Starting parallel execution for {benchmark.name} across all models...\n")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
            futures = {executor.submit(benchmark.run, model_name, model_config, data, args.limit): model_name for model_name, model_config in MODELS.items()}
            
            for future in concurrent.futures.as_completed(futures):
                m_name = futures[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"Model {m_name} failed: {e}")

if __name__ == "__main__":
    main()
