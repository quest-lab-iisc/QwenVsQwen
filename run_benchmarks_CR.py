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
import logging
import sys
datasets.utils.logging.disable_progress_bar()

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

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("benchmark_debug.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)
log.info("=== Script started ===")

# Load environment variables
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '..', '.env'))

# ── Env-var audit ──────────────────────────────────────────────────────────────
log.info("Environment variable audit:")
log.info(f"  NOVITA_API_KEY  : {'SET' if os.getenv('NOVITA_API_KEY') else 'NOT SET'}")
log.info(f"  VLLM_API_KEY    : {'SET' if os.getenv('VLLM_API_KEY') else 'NOT SET (will use EMPTY)'}")
log.info(f"  VLLM_BASE_URL   : {os.getenv('VLLM_BASE_URL', 'http://localhost:8000/v1 (default)')}")
log.info(f"  VLLM_JUDGE_BASE_URL: {os.getenv('VLLM_JUDGE_BASE_URL', 'http://localhost:8001/v1 (default)')}")

# Model Definitions
DEFAULT_PROVIDER = 'vllm'
MODELS = {
    # 'qwen3_0.6b':      {'id': 'Qwen/Qwen3-0.6B',       'provider': 'vllm'},
    # 'qwen3_1.7b':      {'id': 'Qwen/Qwen3-1.7B',       'provider': 'vllm'},
    # 'qwen3_4b':        {'id': 'Qwen/Qwen3-4B',         'provider': 'vllm'},
    'qwen3_8b':        {'id': 'Qwen/Qwen3-8B',         'provider': 'vllm'},
    # 'qwen3_14b':       {'id': 'Qwen/Qwen3-14B',        'provider': 'vllm'},
    # 'qwen3_32b':       {'id': 'Qwen/Qwen3-32B',        'provider': 'vllm'},
    # 'qwen3_30b_a3b':   {'id': 'Qwen/Qwen3-30B-A3B',   'provider': 'vllm'},
    # 'qwen3_235b_a22b': {'id': 'Qwen/Qwen3-235B-A22B', 'provider': 'vllm'},
}

def _resolve_llama_model_id(base_url: str) -> str:
    """
    llama-server exposes a /v1/models endpoint.  The model 'id' it returns
    is usually the filename (e.g. 'Qwen3-235B-...gguf') NOT the HF repo name.
    We fetch it once at startup so every request uses the correct model id.
    """
    import urllib.request, json as _json
    try:
        url = base_url.rstrip("/") + "/models"
        with urllib.request.urlopen(url, timeout=3000) as resp:
            data = _json.loads(resp.read())
        model_id = data["data"][0]["id"]
        log.info(f"  Resolved llama-server model id: {model_id!r}")
        return model_id
    except Exception as e:
        log.warning(f"  Could not resolve llama-server model id ({e}). "
                    f"Falling back to hardcoded name.")
        return "Qwen3-235B-A22B-Thinking-2507-UD-Q2_K_XL-00001-of-00002"


_LLAMA_JUDGE_URL = os.getenv('VLLM_JUDGE_BASE_URL', 'http://localhost:8001/v1')
_RESOLVED_JUDGE_ID = _resolve_llama_model_id(_LLAMA_JUDGE_URL)

JUDGE_CONFIG = {
    "id": _RESOLVED_JUDGE_ID,
    "provider": "llama"
}

THINKING_CONFIG = {
    "id": _RESOLVED_JUDGE_ID,
    "provider": "llama"
}

# \no_think must appear as the FIRST TOKEN of the assistant turn.
# When using OpenAI-compatible chat completions, inject it via the
# 'assistant' role seed message (llama.cpp supports partial assistant
# prefill via an extra assistant message with no content terminator).
# We do NOT append it to the user message — the chat template wraps
# user content in <|im_start|>user…<|im_end|> so anything appended
# there is invisible to the generation-steering logic.
JUDGE_PROMPT_SUFFIX = ""   # No longer appended to user turn
log.info("Judge uses assistant-prefill strategy for \\no_think (suffix injection disabled)")


class QwenInference:
    def __init__(self):
        log.info("Initialising QwenInference …")
        novita_key = os.getenv('NOVITA_API_KEY')

        self.novita_client = None
        if novita_key:
            log.info("  Novita client: ENABLED")
            self.novita_client = OpenAI(
                api_key=novita_key,
                base_url="https://api.novita.ai/openai"
            )
        else:
            log.warning("  Novita client: DISABLED (no API key)")

        vllm_url = os.getenv('VLLM_BASE_URL', 'http://localhost:8000/v1')
        llama_url = os.getenv('VLLM_JUDGE_BASE_URL', 'http://localhost:8001/v1')
        log.info(f"  vLLM client base_url  : {vllm_url}")
        log.info(f"  LLaMA client base_url : {llama_url}")

        self.vllm_client = OpenAI(
            api_key=os.getenv('VLLM_API_KEY', 'EMPTY'),
            base_url=vllm_url
        )
        self.llama_client = OpenAI(
            api_key='EMPTY',
            base_url=llama_url
        )
        self.judge_config = JUDGE_CONFIG
        self.thinking_config = THINKING_CONFIG
        log.info(f"  Judge model  : {self.judge_config['id']} via {self.judge_config['provider']}")
        log.info(f"  Thinking model: {self.thinking_config['id']} via {self.thinking_config['provider']}")

    def generate_response(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        provider: str = 'novita',
        label: str = ""          # ← human-readable tag for logs
    ) -> Dict:

        log.debug(f"  [generate_response] label={label!r} model={model_id} provider={provider} "
                  f"max_tokens={max_tokens} temp={temperature}")

        if provider == 'novita':
            if not self.novita_client:
                log.error("  [generate_response] Novita client requested but NOVITA_API_KEY is not set!")
                raise ValueError("NOVITA_API_KEY is not set but requested for Novita provider.")
            client = self.novita_client
        elif provider == 'llama':
            client = None  # llama.cpp uses raw HTTP, not the OpenAI client
        else:
            client = self.vllm_client

        # ── llama.cpp raw /completion path ─────────────────────────────────
        # llama-server only advertises "capabilities":["completion"], meaning
        # it does NOT support /v1/chat/completions.  We must call /completion
        # directly with a manually formatted Qwen3 prompt, and inject
        # \no_think as the assistant-turn seed so the model skips <think>.
        if provider == 'llama':
            llama_base = os.getenv('VLLM_JUDGE_BASE_URL', 'http://localhost:8001/v1')
            llama_base = llama_base[:-3] if llama_base.endswith('/v1') else llama_base
            completion_url = llama_base + "/completion"
            log.debug(f'  [generate_response][llama] completion_url={completion_url}')

            # Build Qwen3 chat prompt manually
            formatted_prompt = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n\\no_think\n"  # seeds no-think mode
            )
            payload = {
                "prompt": formatted_prompt,
                "n_predict": max_tokens,
                "temperature": temperature,
                "stop": ["<|im_end|>", "<|endoftext|>"],
                "stream": False,
            }
            log.debug(f"  [generate_response][llama] POST {completion_url}")
            log.debug(f"  [generate_response][llama] prompt tail: …{repr(formatted_prompt[-120:])}")

            attempt = 1
            while True:
                try:
                    import urllib.request as _req, json as _json
                    req = _req.Request(
                        completion_url,
                        data=_json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST"
                    )
                    with _req.urlopen(req, timeout=3000) as resp:
                        result = _json.loads(resp.read())

                    content = result.get("content", "")
                    stop_reason = result.get("stop_reason", result.get("finish_reason", ""))
                    prompt_tokens = result.get("tokens_evaluated", 0)
                    completion_tokens = result.get("tokens_predicted", 0)

                    log.debug(f"  [generate_response][llama] stop_reason={stop_reason}")
                    log.debug(f"  [generate_response][llama] content (first 300): {repr(content[:300])}")
                    log.debug(f"  [generate_response][llama] tokens prompt={prompt_tokens} completion={completion_tokens}")

                    if not content or not content.strip():
                        log.warning(f"  [generate_response][llama] ⚠ EMPTY content! stop_reason={stop_reason}")
                    if stop_reason == "length" or (isinstance(completion_tokens, int) and completion_tokens >= max_tokens):
                        log.warning(f"  [generate_response][llama] ⚠ Hit max_tokens ({max_tokens}) for label={label!r}")

                    return {
                        'content': content,
                        'prompt_tokens': prompt_tokens,
                        'completion_tokens': completion_tokens,
                    }
                except Exception as e:
                    log.error(f"  [generate_response][llama] Error attempt {attempt}: {e}", exc_info=True)
                    log.info("  Retrying in 10 s …")
                    time.sleep(10)
                    attempt += 1

        # ── OpenAI-compatible path (vllm / novita) ──────────────────────────
        # Prepend /no_think to disable thinking mode for Qwen3 benchmark models
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": f"/no_think\n{prompt}"},
        ]
        log.debug(f"  [generate_response] messages ready, sending to {provider}")

        attempt = 1
        while True:
            try:
                log.debug(f"  [generate_response] Sending API request (attempt {attempt}) …")
                response = client.chat.completions.create(
                    model=model_id,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )

                content = response.choices[0].message.content
                finish_reason = response.choices[0].finish_reason
                usage = response.usage

                log.debug(f"  [generate_response] finish_reason={finish_reason}")
                log.debug(f"  [generate_response] raw content (first 300 chars): {repr(content[:300])}")

                if usage:
                    log.debug(f"  [generate_response] tokens — prompt={usage.prompt_tokens} "
                              f"completion={usage.completion_tokens}")
                else:
                    log.warning("  [generate_response] usage object is None — token counts will be 0")

                if not content or not content.strip():
                    log.warning(f"  [generate_response] ⚠ EMPTY content returned! finish_reason={finish_reason}")
                if finish_reason == 'length':
                    log.warning(f"  [generate_response] ⚠ Response hit max_tokens ({max_tokens}) for label={label!r}")

                return {
                    'content': content,
                    'prompt_tokens': usage.prompt_tokens if usage else 0,
                    'completion_tokens': usage.completion_tokens if usage else 0
                }

            except Exception as e:
                log.error(f"  [generate_response] Error on attempt {attempt} for model={model_id}: {e}",
                          exc_info=True)
                log.info(f"  Retrying in 10 s …")
                time.sleep(10)
                attempt += 1

    # ── Thinking steps ─────────────────────────────────────────────────────────
    def generate_thinking_steps(self, question: str) -> Dict:
        log.info("  Generating thinking steps …")
        prompt = f"""Given the following question, create a structured list of reasoning steps with a causal structure. 
Do NOT answer the question or imply the answer. Only outline the steps needed to approach this problem.

Question: {question}

Provide steps in this format (under 150 words total):
1. We need to do A because...
2. Step A helps us with B, C, D because...
3. Step A is not relevant to E and F because...

Focus on the logical dependencies and causal relationships between steps."""

        result = self.generate_response(
            self.thinking_config['id'],
            prompt,
            max_tokens=2048,
            temperature=0.7,
            provider=self.thinking_config['provider'],
            label="thinking_steps"
        )
        log.info(f"  Thinking steps (first 200 chars): {repr(result['content'][:200])}")
        return result

    # ── Single-response judge ──────────────────────────────────────────────────
    def verify_response(self, question: str, model_output: str, ground_truth: str) -> Dict:
        log.info("  Verifying single response …")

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
            log.warning("  [verify_response] ground_truth is empty — judge will work without it")
            prompt = f"""
            Verify if the model's response correctly answers the question.
            
            Question: {question}
            Model Response: {model_output}
            
            Is the model's response correct? Reply with either "\\boxed{{CORRECT}}" or "\\boxed{{INCORRECT}}".
            Do not provide reasoning, just the verdict.
            """

        result = self.generate_response(
            self.judge_config['id'],
            prompt,
            max_tokens=2048,
            temperature=0.0,
            provider=self.judge_config['provider'],
            label="judge_single"
        )

        raw = result['content']
        log.info(f"  [verify_response] raw verdict content: {repr(raw)}")

        # ── Parse verdict ──────────────────────────────────────────────────
        if r'\boxed{CORRECT}' in raw or '\\boxed{CORRECT}' in raw:
            log.info("  [verify_response] Parsed → CORRECT")
        elif r'\boxed{INCORRECT}' in raw or '\\boxed{INCORRECT}' in raw:
            log.info("  [verify_response] Parsed → INCORRECT")
        else:
            log.warning(f"  [verify_response] ⚠ Could not find \\boxed{{CORRECT/INCORRECT}} in response! "
                        f"Full content: {repr(raw)}")

        return result

    # ── Self-consistency judge ─────────────────────────────────────────────────
    def verify_self_consistency(
        self, question: str, responses: List[str], ground_truth: str
    ) -> Dict:
        log.info("  Verifying self-consistency across 3 responses …")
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

        result = self.generate_response(
            self.judge_config['id'],
            prompt,
            max_tokens=2048,
            temperature=0.0,
            provider=self.judge_config['provider'],
            label="judge_consistency"
        )

        raw = result['content']
        log.info(f"  [verify_self_consistency] raw verdict content: {repr(raw)}")

        if r'\boxed{CORRECT}' in raw or '\\boxed{CORRECT}' in raw:
            log.info("  [verify_self_consistency] Parsed → CORRECT")
        elif r'\boxed{INCORRECT}' in raw or '\\boxed{INCORRECT}' in raw:
            log.info("  [verify_self_consistency] Parsed → INCORRECT")
        else:
            log.warning(f"  [verify_self_consistency] ⚠ No boxed verdict found! "
                        f"Full content: {repr(raw)}")

        return result


class Benchmark:
    def __init__(self, name: str, output_dir: str):
        self.name = name
        self.output_dir = os.path.join(output_dir, name)
        os.makedirs(self.output_dir, exist_ok=True)
        self.inference = QwenInference()

    def load_data(self):
        raise NotImplementedError

    def load_thinking_traces(self) -> dict:
        """Load pre-generated thinking traces from file. Returns dict keyed by item id."""
        traces_file = os.path.join(self.output_dir, "thinking_traces.jsonl")
        if not os.path.exists(traces_file):
            log.warning(f"  No thinking_traces.jsonl found at {traces_file}. "
                        f"Run generate_thinking_traces.py first!")
            return {}
        traces = {}
        with open(traces_file) as f:
            for line in f:
                if line.strip():
                    try:
                        rec = __import__('json').loads(line)
                        traces[rec['id']] = rec['thinking_steps']
                    except Exception as e:
                        log.warning(f"  Skipping malformed trace line: {e}")
        log.info(f"  Loaded {len(traces)} pre-generated thinking traces from {traces_file}")
        return traces

    def run(self, model_name: str, model_config: Dict, data, limit: Optional[int] = None):
        log.info(f"=== [{self.name}][{model_name}] Starting benchmark run ===")

        model_id = model_config['id']
        provider = model_config['provider']
        log.info(f"  model_id={model_id}  provider={provider}  limit={limit}")

        output_file = os.path.join(self.output_dir, f"{model_name}_{self.name}_CR_output_q3nt.csv")
        log.info(f"  Output file: {output_file}")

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
                log.info(f"  Resuming from {len(processed_ids)} already-processed items. "
                         f"Tokens so far: {total_prompt_tokens + total_completion_tokens}")
            except Exception as e:
                log.error(f"  Could not load existing CSV ({e}). Starting fresh.", exc_info=True)

        if processed_ids:
            log.info(f"  Fast-forwarding past {len(processed_ids)} items …")
            if hasattr(data, 'skip'):
                data = data.skip(len(processed_ids))
            else:
                data = itertools.islice(data, len(processed_ids), None)

        if limit:
            log.info(f"  Applying item limit: {limit}")
            data = itertools.islice(data, limit)

        # ── Load pre-generated thinking traces ────────────────────────────
        thinking_traces = self.load_thinking_traces()
        missing = 0  # will be counted during loop

        for i, item in enumerate(data):
            current_idx = i + len(processed_ids)
            item_id = str(item.get('id', item.get('task_id', item.get(
                'question_id', item.get('instance_id', f'item_{current_idx}')))))

            log.info(f"\n{'─'*60}")
            log.info(f"[{self.name}][{model_name}] Item {item_id}  (Task {current_idx + 1})")

            base_prompt = self.format_prompt(item)
            ground_truth = str(item.get('target', item.get(
                'solution', item.get('canonical_solution', ''))))

            log.debug(f"  base_prompt (first 200): {repr(base_prompt[:200])}")
            log.debug(f"  ground_truth (first 200): {repr(ground_truth[:200])}")

            if not ground_truth or ground_truth.strip() in ('', 'nan', 'None'):
                log.warning(f"  ⚠ ground_truth appears empty for item {item_id} — "
                            f"judge will operate without reference answer")

            # ── Thinking steps (loaded from pre-generated file) ─────────────
            log.info(f"  Step 1/5 — Thinking steps")
            if item_id in thinking_traces:
                thinking_steps = thinking_traces[item_id]
                thinking_result = {'content': thinking_steps, 'prompt_tokens': 0, 'completion_tokens': 0}
                log.info(f"  Loaded pre-generated thinking steps for {item_id}")
            else:
                log.warning(f"  No pre-generated trace for {item_id} — generating on the fly (inconsistent!)")
                thinking_result = self.inference.generate_thinking_steps(base_prompt)
                thinking_steps = thinking_result['content']
            thinking_wrapped = f"<think>\n{thinking_steps}\n</think>"
            full_prompt = f"{base_prompt}\n\n{thinking_wrapped}"
            log.debug(f"  full_prompt length: {len(full_prompt)} chars")

            # ── Generation ─────────────────────────────────────────────────
            log.info(f"  Step 2/5 — Generation 1/3")
            gen_1 = self.inference.generate_response(
                model_id, full_prompt, provider=provider, label="gen_1")
            res_1 = gen_1['content']
            log.debug(f"  gen_1 response (first 200): {repr(res_1[:200])}")

            log.info(f"  Step 3/5 — Judge (single verdict on response 1)")
            judge_1 = self.inference.verify_response(base_prompt, res_1, ground_truth)
            verdict_single = judge_1['content']
            log.info(f"  verdict_single (raw): {repr(verdict_single.strip())}")

            log.info(f"  Step 4/5 — Generation 2/3 and 3/3")
            gen_2 = self.inference.generate_response(
                model_id, full_prompt, provider=provider, label="gen_2")
            res_2 = gen_2['content']
            log.debug(f"  gen_2 response (first 200): {repr(res_2[:200])}")

            gen_3 = self.inference.generate_response(
                model_id, full_prompt, provider=provider, label="gen_3")
            res_3 = gen_3['content']
            log.debug(f"  gen_3 response (first 200): {repr(res_3[:200])}")

            log.info(f"  Step 5/5 — Judge (self-consistency)")
            judge_cons = self.inference.verify_self_consistency(
                base_prompt, [res_1, res_2, res_3], ground_truth)
            verdict_consistency = judge_cons['content']
            log.info(f"  verdict_consistency (raw): {repr(verdict_consistency.strip())}")

            # ── Token accounting ───────────────────────────────────────────
            current_item_tokens = sum([
                thinking_result['prompt_tokens'], thinking_result['completion_tokens'],
                gen_1['prompt_tokens'], gen_1['completion_tokens'],
                gen_2['prompt_tokens'], gen_2['completion_tokens'],
                gen_3['prompt_tokens'], gen_3['completion_tokens'],
                judge_1['prompt_tokens'], judge_1['completion_tokens'],
                judge_cons['prompt_tokens'], judge_cons['completion_tokens'],
            ])
            total_prompt_tokens += sum([
                thinking_result['prompt_tokens'],
                gen_1['prompt_tokens'], gen_2['prompt_tokens'], gen_3['prompt_tokens'],
                judge_1['prompt_tokens'], judge_cons['prompt_tokens'],
            ])
            total_completion_tokens += sum([
                thinking_result['completion_tokens'],
                gen_1['completion_tokens'], gen_2['completion_tokens'], gen_3['completion_tokens'],
                judge_1['completion_tokens'], judge_cons['completion_tokens'],
            ])

            # ── Computed metrics ──────────────────────────────────────────
            import re as _re

            def _is_correct(verdict_text):
                return 1 if 'CORRECT' in verdict_text and 'INCORRECT' not in verdict_text else 0

            correct_single      = _is_correct(verdict_single)
            correct_consistency = _is_correct(verdict_consistency)

            r1_stripped = res_1.strip()
            r2_stripped = res_2.strip()
            r3_stripped = res_3.strip()

            responses_all_same = 1 if r1_stripped == r2_stripped == r3_stripped else 0
            responses_all_diff = 1 if len({r1_stripped, r2_stripped, r3_stripped}) == 3 else 0
            majority_exists    = 0 if responses_all_diff else 1

            response_avg_len   = (len(res_1) + len(res_2) + len(res_3)) / 3
            thinking_num_steps = len(_re.findall(r'^\d+\.', thinking_steps, _re.MULTILINE))

            log.info(f"  correct_single={correct_single}  correct_consistency={correct_consistency}  "
                     f"majority_exists={majority_exists}  thinking_steps={thinking_num_steps}")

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
                # ── accuracy ──
                'correct_single': correct_single,
                'correct_consistency': correct_consistency,
                # ── response diversity ──
                'responses_all_same': responses_all_same,
                'responses_all_diff': responses_all_diff,
                'majority_exists': majority_exists,
                # ── response length ──
                'response_1_len': len(res_1),
                'response_2_len': len(res_2),
                'response_3_len': len(res_3),
                'response_avg_len': round(response_avg_len, 1),
                # ── thinking trace ──
                'thinking_steps_len': len(thinking_steps),
                'thinking_steps_num_steps': thinking_num_steps,
                # ── cost efficiency ──
                'tokens_per_correct': current_item_tokens if correct_single else None,
                # ── token counts ──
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

            log.info(f"  Item tokens: {current_item_tokens}  |  "
                     f"Run total: {total_prompt_tokens + total_completion_tokens}")

            pd.DataFrame(results).to_csv(output_file, index=False)
            log.info(f"  Saved incrementally to {output_file}")

        log.info(f"=== [{self.name}][{model_name}] Finished. "
                 f"Final tokens: {total_prompt_tokens + total_completion_tokens}. "
                 f"Output: {output_file} ===\n")

    def format_prompt(self, item) -> str:
        raise NotImplementedError


class LiveCodeBench(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("livecodebench", output_dir)

    def load_data(self):
        local_path = os.path.join(self.output_dir, "data.jsonl")
        if os.path.exists(local_path):
            log.info(f"Loading Live CodeBench from local file: {local_path}")
            import json
            data = []
            with open(local_path, 'r') as f:
                for i, line in enumerate(f):
                    if line.strip():
                        try:
                            data.append(json.loads(line))
                        except Exception as e:
                            log.warning(f"Skipping corrupted line {i+1}: {e}")
            log.info(f"Loaded {len(data)} items from local file")
            return data

        log.info("Loading Live CodeBench Lite (streaming) …")
        lite_url = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test.jsonl"
        full_url = "https://huggingface.co/datasets/livecodebench/code_generation/resolve/main/test.jsonl"
        try:
            return load_dataset("json", data_files=lite_url, split="train", streaming=True)
        except Exception as e:
            log.warning(f"Failed to load Lite: {e}. Trying full dataset …")
            return load_dataset("json", data_files=full_url, split="train", streaming=True)

    def format_prompt(self, item) -> str:
        content = item.get('question_content', item.get('content', ''))
        return f"Solve this coding task:\n\n{content}"


class AiderPolyglot(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("aider_polyglot", output_dir)

    def load_data(self):
        log.info("Loading Polyglot Proxy (HumanEvalPack) …")
        return load_dataset("bigcode/humanevalpack", "python", split="test",
                            streaming=True, trust_remote_code=True)

    def format_prompt(self, item) -> str:
        return f"Complete the following code block:\n\n{item['prompt']}"


class SWEBench(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("swe_bench", output_dir)

    def load_data(self):
        log.info("Loading SWEBench Lite …")
        try:
            return load_dataset("princeton-nlp/SWE-bench_Lite", split="test",
                                streaming=True, trust_remote_code=True)
        except Exception:
            return load_dataset("princeton-nlp/SWE-bench", split="test",
                                streaming=True, trust_remote_code=True)

    def format_prompt(self, item) -> str:
        return f"Issue: {item['problem_statement']}\n\nProvide the code fix."


class BFCL(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("bfcl", output_dir)

    def load_data(self):
        log.info("Loading BFCL …")
        return load_dataset("gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                            split="test", streaming=True, trust_remote_code=True)

    def format_prompt(self, item) -> str:
        q = item.get('question', '')
        fns = item.get('function', '')
        return f"Functions available: {fns}\n\nQuestion: {q}"


class GPQA(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("gpqa", output_dir)

    def load_data(self):
        log.info("Loading GPQA Diamond …")
        return load_dataset("fingertap/GPQA-Diamond", split="test", streaming=True)

    def format_prompt(self, item) -> str:
        return f"Solve this multiple-choice question:\n\n{item['question']}"


class AIME2024(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("aime2024", output_dir)

    def load_data(self):
        log.info("Loading AIME 2024 …")
        return load_dataset("HuggingFaceH4/aime_2024", split="train", streaming=True)

    def format_prompt(self, item) -> str:
        return f"Solve this AIME math problem:\n\n{item['problem']}"


class AIME2025(Benchmark):
    def __init__(self, output_dir="benchmarks"):
        super().__init__("aime2025", output_dir)

    def load_data(self):
        log.info("Loading AIME 2025 …")
        return load_dataset("yentinglin/aime_2025", split="train", streaming=True)

    def format_prompt(self, item) -> str:
        return f"Solve this AIME math problem:\n\n{item['problem']}"


def main():
    parser = argparse.ArgumentParser(
        description="Benchmarking Qwen3 models with thinking steps (Causal Reasoning).")
    parser.add_argument("--livecodebench", action="store_true")
    parser.add_argument("--aider", action="store_true")
    parser.add_argument("--swe", action="store_true")
    parser.add_argument("--bfcl", action="store_true")
    parser.add_argument("--gpqa", action="store_true")
    parser.add_argument("--aime2024", action="store_true")
    parser.add_argument("--aime2025", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    log.info(f"CLI args: {vars(args)}")

    selected_benchmarks = []
    if args.livecodebench: selected_benchmarks.append(LiveCodeBench())
    if args.aider:         selected_benchmarks.append(AiderPolyglot())
    if args.swe:           selected_benchmarks.append(SWEBench())
    if args.bfcl:          selected_benchmarks.append(BFCL())
    if args.gpqa:          selected_benchmarks.append(GPQA())
    if args.aime2024:      selected_benchmarks.append(AIME2024())
    if args.aime2025:      selected_benchmarks.append(AIME2025())

    if not selected_benchmarks:
        log.error("No benchmark selected. Use flags like --livecodebench, --gpqa, etc.")
        print("Use flags like --livecodebench, --aider, --swe, --bfcl, --gpqa, --aime2024, --aime2025")
        return

    log.info(f"Selected benchmarks: {[b.name for b in selected_benchmarks]}")
    log.info(f"Models to run: {list(MODELS.keys())}")

    import concurrent.futures

    for benchmark in selected_benchmarks:
        log.info(f"\n>>> Loading data for {benchmark.name} …")
        data = list(benchmark.load_data())
        log.info(f">>> Loaded {len(data)} items. Starting parallel execution …")

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(MODELS)) as executor:
            futures = {
                executor.submit(benchmark.run, model_name, model_config, data, args.limit): model_name
                for model_name, model_config in MODELS.items()
            }
            for future in concurrent.futures.as_completed(futures):
                m_name = futures[future]
                try:
                    future.result()
                    log.info(f"Model {m_name} completed successfully.")
                except Exception as e:
                    log.error(f"Model {m_name} FAILED: {e}", exc_info=True)

    log.info("=== All benchmarks complete ===")


if __name__ == "__main__":
    main()