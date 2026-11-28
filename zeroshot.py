import os, re, json
import ollama
import pandas as pd

from prompts import SYSTEM_PROMPT, USER_PROMPT


DATA_URL = "hf://datasets/copenlu/scientific-exaggeration-detection/test.jsonl"
VALID_LABELS = ("exaggerates", "same", "downplays")

# Uncomment one of these, depending on the condition being run 
# OUT_CSV = "results/base_zeroshot_results.csv" # for the base condition
# OUT_CSV = "results/ft_zeroshot_results.csv"   # for the fine-tuned condition

# Uncomment the matching Ollama model for the selected condition:
# MODEL_NAME = "mistral:latest"
# MODEL_NAME = "mistral-ft"

ZEROSHOT_PROMPT = f"""{SYSTEM_PROMPT}\n\n{USER_PROMPT}"""


# Get prediction label
def extract_prediction(text: str) -> str:
    matches = re.findall(r"Prediction\s*:\s*[\[\(\"'`*]*\s*(exaggerates|same|downplays)\b",  # in case the output does not follow format
                         str(text), re.IGNORECASE)
    return matches[-1].lower() if matches else "none" #  if none is found (e.g. token/context limit is reached)

# Load dataset (or resume from existing checkpoint)
if os.path.exists(OUT_CSV):
    df = pd.read_csv(OUT_CSV, keep_default_na=False, encoding="utf-8")
else:
    df = pd.read_json(DATA_URL, lines=True)
    df["prediction"] = ""
    df["full_responses"] = ""

for idx, row in df.iterrows():
    # Skip rows that have already been processed from checkpoints
    if str(row["prediction"]).strip() != "":
        continue

    prompt = ZEROSHOT_PROMPT.format(
        abstract_conclusion=row["abstract_conclusion"],
        press_release_conclusion=row["press_release_conclusion"])
    response = ollama.generate(model=MODEL_NAME, prompt=prompt, options={"temperature": 0.0})["response"]
    prediction = extract_prediction(response)

    df.at[idx, "prediction"] = prediction
    df.at[idx, "full_responses"] = json.dumps([response], ensure_ascii=False)

    # Checkpoint every row to continue from in case interrupted
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    print(f"Row {idx} - predicted: {prediction}, actual: {row['exaggeration_label']}", flush=True)

valid_df = df[df["prediction"] != "none"]
print(f"Accuracy (unbalanced): {(valid_df['prediction'] == valid_df['exaggeration_label']).mean():.2f}")