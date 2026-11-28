import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
ADAPTER = "./mistral-ft"
MERGED_DIR = "./mistral-ft-merged"

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cpu")
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()

model.save_pretrained(MERGED_DIR)
tokenizer.save_pretrained(MERGED_DIR)
print("Merged model saved to", MERGED_DIR)