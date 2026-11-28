import random
import torch
import pandas as pd
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer
from prompts import SYSTEM_PROMPT, USER_PROMPT

MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
OUT_DIR = "./mistral-ft"
TRAIN_URL = "hf://datasets/copenlu/scientific-exaggeration-detection/train.jsonl"
MAIN_PROMPT = f"{SYSTEM_PROMPT}\n\n{USER_PROMPT}"

STRENGTH_PROMPT = """Assign a score (S) to classify the claim strength to the following {source_type} conclusion:
- No relationship (S=0)
- Correlation (S=1)
- Conditional causation (S=2)
- Causation (S=3)

Statement: {statement}

End with:
Score: <0, 1, 2, or 3>"""

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

def format_example(user_msg: str, assistant_msg: str) -> dict:
    # Apply the chat template to a single pair
    messages = [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]
    return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

# Build training examples (label + claim strength)
df = pd.read_json(TRAIN_URL, lines=True)
examples = []
for _, row in df.iterrows():
    # T1: Main label task
    examples.append(format_example(
        MAIN_PROMPT.format(
            abstract_conclusion=row["abstract_conclusion"],
            press_release_conclusion=row["press_release_conclusion"],
        ).strip(),
        f"Prediction: {str(row['exaggeration_label']).strip().lower()}",
    ))
    # T2: Claim strength tasks
    examples.append(format_example(
        STRENGTH_PROMPT.format(source_type="scientific abstract", statement=row["abstract_conclusion"]),
        f"Score: {int(row['abstract_strength'])}",
    ))
    examples.append(format_example(
        STRENGTH_PROMPT.format(source_type="press release", statement=row["press_release_conclusion"]),
        f"Score: {int(row['press_release_strength'])}",
    ))

random.Random(42).shuffle(examples)
dataset = Dataset.from_list(examples)

# Load quantized base model and attach LoRA adapter
use_bf16 = torch.cuda.is_bf16_supported()
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_config, device_map="auto")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)

# Based on Wright & Augenstein's approach
train_args = SFTConfig(
    output_dir=OUT_DIR,
    num_train_epochs=5,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    warmup_steps=50,
    weight_decay=0.001,
    learning_rate=0.0002, # standard QLoRA for 7B
    gradient_checkpointing=True,
    optim="paged_adamw_8bit",
    bf16=use_bf16,
    fp16=not use_bf16,
    max_seq_length=1024,
    dataset_text_field="text",
    save_strategy="no",
    report_to="none",
)

trainer = SFTTrainer(model=model, train_dataset=dataset, processing_class=tokenizer, peft_config=lora_config, args=train_args)
trainer.train()
trainer.model.save_pretrained(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print(f"Fine-tuning complete :)")