import argparse
import subprocess
import os

def main():
    parser = argparse.ArgumentParser(description="Helper script to launch vLLM server for Qwen3 models.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B", help="Model ID to serve")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="GPU memory utilization")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Number of GPUs to use")
    parser.add_argument("--max-model-len", type=int, default=8192, help="Maximum model context length")
    parser.add_argument("--enforce-eager", action="store_true", default=False, help="Disable CUDA graph capture")
    parser.add_argument("--dtype", type=str, default="half", help="Model dtype (half/bfloat16/float16/auto)")
    
    args = parser.parse_args()
    
    command = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--port", str(args.port),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--max-model-len", str(args.max_model_len),
        "--dtype", args.dtype,
        "--trust-remote-code"
    ]
    
    if args.enforce_eager:
        command.append("--enforce-eager")
    
    print(f"Launching vLLM server: {' '.join(command)}")
    try:
        subprocess.run(command, check=True)
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except Exception as e:
        print(f"Error launching server: {e}")

if __name__ == "__main__":
    main()