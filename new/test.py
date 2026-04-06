from dotenv import load_dotenv
import os

load_dotenv()

print(os.getenv("VLLM_BASE_URL"))