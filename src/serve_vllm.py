import argparse
import subprocess
import os

def main():
    parser = argparse.ArgumentParser(description="Helper script to launch vLLM server for Qwen3 models.")
    parser.add_argument("--model", type=str, default="qwen/qwen3-4b-fp8", help="Model ID to serve")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="GPU memory utilization")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Number of GPUs to use")
    
    args = parser.parse_args()
    
    command = [
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.model,
        "--port", str(args.port),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--tensor-parallel-size", str(args.tensor_parallel_size),
        "--trust-remote-code"
    ]
    
    print(f"Launching vLLM server: {' '.join(command)}")
    try:
        subprocess.run(command, check=True)
    except KeyboardInterrupt:
        print("\nServer stopped.")
    except Exception as e:
        print(f"Error launching server: {e}")

if __name__ == "__main__":
    main()
