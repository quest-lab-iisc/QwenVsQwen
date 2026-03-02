# Qwen3 Benchmarking Suite
**Version: V 0.1.0**

An LLM benchmarking suite designed to evaluate the performance of **Qwen3 models** (4B to 235B parameters) across various benchmarks including coding, reasoning, and academic datasets.

## 🌟 Project Purpose
This suite evaluates how different Qwen3 model sizes handle complex reasoning and coding tasks. It features advanced evaluation techniques to improve response quality and understand model scaling behaviors.

### Key Evaluation Techniques
- **Self-Consistency (Majority Vote)**: Generates 3 responses per prompt and verifies if the majority of answers are functionally identical and correct.
- **Thinking Steps (Chain-of-Thought)**: For the "Causal Reasoning (CR)" mode, it pre-calculates logical reasoning paths using a high-powered model (`qwen/qwen3-max`) to guide the smaller models.
- **Automated Judging**: Uses `qwen/qwen3-max` as an automated judge to verify correctness against ground truth.

---

## 📂 Project Structure

- `src/run_benchmarks_NT.py`: Standard benchmarking script using direct inference ("No Thinking").
- `src/run_benchmarks_CR.py`: Advanced benchmarking using thinking steps/causal reasoning.
- `src/serve_vllm.py`: Utility script to launch local vLLM instances for serving models.
- `src/merge_results.py`: Tool to consolidate CSV results from multiple models for analysis.
- `requirements.txt`: Python dependencies.

---

## 🛠 Technical Stack

### Providers & Models
- **Cloud Provider**: [Novita AI](https://novita.ai/) (OpenAI-compatible API).
- **Local Provider**: [vLLM](https://github.com/vllm-project/vllm) for local GPU serving.
- **Evaluated Models**: `qwen3_4b`, `qwen3_30b`, `qwen3_32b`, `qwen3_235b`.
- **Judge Model**: `qwen/qwen3-max` (recommended to run on Novita for accuracy).

### Supported Benchmarks
- `LiveCodeBench`: Coding challenges (`--livecodebench`)
- `Aider Polyglot`: Multi-language coding tasks (`--aider`)
- `SWE-Bench Lite`: Real-world software engineering issues (`--swe`)
- `BFCL`: Berkeley Function Calling Leaderboard (`--bfcl`)
- `GPQA`: High-quality academic reasoning questions (`--gpqa`)
- `AIME 2024`: American Invitational Mathematics Examination (`--aime2024`)

---

## 🚀 Getting Started

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Environment Setup
Create a `.env` file in the root directory:
```env
# Required for Cloud inference
NOVITA_API_KEY=your_novita_api_key_here

# Required for Local inference (default values)
VLLM_API_KEY=EMPTY
VLLM_BASE_URL=http://localhost:8000/v1
```

### 3. Serving Locally with vLLM
If you have local GPUs, you can serve Qwen3 models locally:
```bash
# Launch a 4B model locally on port 8000
python src/serve_vllm.py --model qwen/qwen3-4b-fp8 --port 8000
```

---

## ⚙️ Configuration

You can configure which models run on which provider by editing the scripts directly.

### Switching All Models at Once
At the top of the benchmark scripts, set `DEFAULT_PROVIDER`:
```python
DEFAULT_PROVIDER = 'novita' # Use Cloud API
# OR
DEFAULT_PROVIDER = 'vllm'   # Use Local Server
```

### Per-Model Granular Control
You can mix and match providers in the `MODELS` dictionary:
```python
MODELS = {
    'qwen3_4b': {'id': 'qwen/qwen3-4b-fp8', 'provider': 'vllm'},      # Local
    'qwen3_32b': {'id': 'qwen/qwen3-32b-fp8', 'provider': 'novita'},  # Cloud
}
```

---

## 🏃 Running Benchmarks

### Standard Inference (NT)
```bash
python src/run_benchmarks_NT.py --livecodebench --gpqa --limit 10
```

### Thinking Steps Inference (CR)
```bash
python src/run_benchmarks_CR.py --livecodebench --limit 5
```

---

## 📊 Analysis & Data Consolidation

The `src/merge_results.py` tool merges results from different model sizes into single CSVs for side-by-side comparison.

| Command | Purpose |
| :--- | :--- |
| `python src/merge_results.py livecodebench --mode NT` | Merges NT results for LiveCodeBench. |
| `python src/merge_results.py gpqa --mode CR` | Merges CR results for GPQA. |

**Key Features of Analysis:**
- **Alignment**: Automatically joins results across all model sizes by Task ID.
- **Token Aggregation**: Calculates token usage for single-pass and total triple-pass (consistency) runs.
- **Side-by-Side Comparison**: Prefixes columns (e.g., `4b_verdict_single`, `235b_verdict_consistency`) for easy evaluation.
