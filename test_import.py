import sys
print("Before import torch")
sys.stdout.flush()
try:
    import torch
    print("After import torch")
    sys.stdout.flush()
except Exception as e:
    print("Exception importing torch:", e)

print("Before import transformers")
sys.stdout.flush()
try:
    import transformers
    print("After import transformers")
    sys.stdout.flush()
except Exception as e:
    print("Exception importing transformers:", e)

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
print("Imports done")
sys.stdout.flush()

MODEL_PATH = "./flan-t5-style-translator-final"
print("Loading model...")
sys.stdout.flush()
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    print("Tokenizer loaded.")
    sys.stdout.flush()
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH, low_cpu_mem_usage=True, torch_dtype=torch.bfloat16)
    print("Model loaded.")
    sys.stdout.flush()
except Exception as e:
    print("Exception loading model:", e)
