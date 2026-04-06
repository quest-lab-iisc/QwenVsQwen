import os
import json
import argparse
import logging
import sys
import time
import urllib.request
from datasets import load_dataset
from dotenv import load_dotenv

"""
Pre-generates thinking traces for all benchmark items using the judge model (235B).
Run this ONCE before evaluating any model. Output is saved to:
  benchmarks/<benchmark_name>/thinking_traces.jsonl

Each line: {"id": "...", "base_prompt": "...", "thinking_steps": "..."}

Usage:
  python generate_thinking_traces.py --gpqa --aime2024 --limit 50
"""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

# ── llama-server config ────────────────────────────────────────────────────────
LLAMA_BASE_URL = os.getenv('VLLM_JUDGE_BASE_URL', 'http://localhost:8001/v1')
LLAMA_BASE_URL = LLAMA_BASE_URL[:-3] if LLAMA_BASE_URL.endswith('/v1') else LLAMA_BASE_URL
COMPLETION_URL = LLAMA_BASE_URL + "/completion"
log.info(f"Judge completion endpoint: {COMPLETION_URL}")


def call_llama(prompt: str, max_tokens: int = 400, temperature: float = 0.7) -> str:
    """Call llama-server /completion with Qwen3 chat format + \\no_think."""
    formatted = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n\\no_think\n"
    )
    payload = {
        "prompt": formatted,
        "n_predict": max_tokens,
        "temperature": temperature,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "stream": False,
    }
    attempt = 1
    while True:
        try:
            req = urllib.request.Request(
                COMPLETION_URL,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                result = json.loads(resp.read())
            return result.get("content", "").strip()
        except Exception as e:
            log.error(f"  llama call failed (attempt {attempt}): {e}. Retrying in 10s...")
            time.sleep(10)
            attempt += 1


def generate_thinking_steps(base_prompt: str) -> str:
    prompt = f"""Given the following question, create a structured list of reasoning steps with a causal structure.
Do NOT answer the question or imply the answer. Only outline the steps needed to approach this problem.

Question: {base_prompt}

Provide steps in this format (under 150 words total):
1. We need to do A because...
2. Step A helps us with B, C, D because...
3. Step A is not relevant to E and F because...

Focus on the logical dependencies and causal relationships between steps."""
    return call_llama(prompt, max_tokens=400, temperature=0.7)


def get_item_id(item, idx):
    return str(item.get('id', item.get('task_id', item.get(
        'question_id', item.get('instance_id', f'item_{idx}')))))


def run_for_benchmark(name: str, data: list, output_dir: str, limit=None):
    out_dir = os.path.join(output_dir, name)
    os.makedirs(out_dir, exist_ok=True)
    traces_file = os.path.join(out_dir, "thinking_traces.jsonl")

    # Load already-done IDs so we can resume
    done_ids = set()
    if os.path.exists(traces_file):
        with open(traces_file, 'r') as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)['id'])
                    except Exception:
                        pass
        log.info(f"[{name}] Resuming — {len(done_ids)} traces already exist.")

    items = data[:limit] if limit else data
    total = len(items)

    with open(traces_file, 'a') as f:
        for idx, item in enumerate(items):
            item_id = get_item_id(item, idx)
            if item_id in done_ids:
                log.info(f"[{name}] Skipping {item_id} (already done)")
                continue

            base_prompt = format_prompt(name, item)
            log.info(f"[{name}] Generating trace {idx+1}/{total} — id={item_id}")

            thinking_steps = generate_thinking_steps(base_prompt)
            log.info(f"  → {len(thinking_steps)} chars generated")

            record = {
                "id": item_id,
                "base_prompt": base_prompt,
                "thinking_steps": thinking_steps,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()

    log.info(f"[{name}] Done. Traces saved to {traces_file}")


def format_prompt(benchmark_name: str, item: dict) -> str:
    if benchmark_name == "livecodebench":
        content = item.get('question_content', item.get('content', ''))
        return f"Solve this coding task:\n\n{content}"
    elif benchmark_name == "aider_polyglot":
        return f"Complete the following code block:\n\n{item['prompt']}"
    elif benchmark_name == "swe_bench":
        return f"Issue: {item['problem_statement']}\n\nProvide the code fix."
    elif benchmark_name == "bfcl":
        return f"Functions available: {item.get('function', '')}\n\nQuestion: {item.get('question', '')}"
    elif benchmark_name == "gpqa":
        return f"Solve this multiple-choice question:\n\n{item['question']}"
    elif benchmark_name in ("aime2024", "aime2025"):
        return f"Solve this AIME math problem:\n\n{item['problem']}"
    return str(item)


def load_data(benchmark_name: str):
    log.info(f"Loading data for {benchmark_name}...")
    if benchmark_name == "livecodebench":
        local = f"benchmarks/livecodebench/data.jsonl"
        if os.path.exists(local):
            data = []
            with open(local) as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            return data
        ds = load_dataset("json",
            data_files="https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test.jsonl",
            split="train", streaming=True)
        return list(ds)
    elif benchmark_name == "aider_polyglot":
        return list(load_dataset("bigcode/humanevalpack", "python", split="test",
                                 streaming=True, trust_remote_code=True))
    elif benchmark_name == "swe_bench":
        return list(load_dataset("princeton-nlp/SWE-bench_Lite", split="test",
                                 streaming=True, trust_remote_code=True))
    elif benchmark_name == "bfcl":
        return list(load_dataset("gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                                 split="test", streaming=True, trust_remote_code=True))
    elif benchmark_name == "gpqa":
        return list(load_dataset("fingertap/GPQA-Diamond", split="test", streaming=True))
    elif benchmark_name == "aime2024":
        return list(load_dataset("HuggingFaceH4/aime_2024", split="train", streaming=True))
    elif benchmark_name == "aime2025":
        return list(load_dataset("yentinglin/aime_2025", split="train", streaming=True))
    raise ValueError(f"Unknown benchmark: {benchmark_name}")


def main():
    parser = argparse.ArgumentParser(description="Pre-generate thinking traces for all benchmarks.")
    parser.add_argument("--livecodebench", action="store_true")
    parser.add_argument("--aider",         action="store_true")
    parser.add_argument("--swe",           action="store_true")
    parser.add_argument("--bfcl",          action="store_true")
    parser.add_argument("--gpqa",          action="store_true")
    parser.add_argument("--aime2024",      action="store_true")
    parser.add_argument("--aime2025",      action="store_true")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max items per benchmark (default: all)")
    parser.add_argument("--output-dir", default="benchmarks")
    args = parser.parse_args()

    selected = []
    if args.livecodebench: selected.append("livecodebench")
    if args.aider:         selected.append("aider_polyglot")
    if args.swe:           selected.append("swe_bench")
    if args.bfcl:          selected.append("bfcl")
    if args.gpqa:          selected.append("gpqa")
    if args.aime2024:      selected.append("aime2024")
    if args.aime2025:      selected.append("aime2025")

    if not selected:
        print("Specify at least one benchmark: --gpqa --aime2024 etc.")
        return

    for name in selected:
        data = load_data(name)
        log.info(f"Loaded {len(data)} items for {name}")
        run_for_benchmark(name, data, args.output_dir, limit=args.limit)

    log.info("=== All thinking traces generated ===")


if __name__ == "__main__":
    main()