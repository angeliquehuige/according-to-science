import os, re, json
from collections import Counter
import pandas as pd
from cogitator import OllamaLLM, SelfConsistency

from prompts import SYSTEM_PROMPT, USER_PROMPT

DATA_URL = "hf://datasets/copenlu/scientific-exaggeration-detection/test.jsonl"
VALID_LABELS = ("exaggerates", "same", "downplays")

# Uncomment one of these, depending on the condition being run 
# OUT_CSV = "results/base_CoT_results.csv" # for the base condition
# OUT_CSV = "results/ft_CoT_results.csv"   # for the fine-tuned condition

# Uncomment the matching Ollama model for the selected condition:
# MODEL_NAME = "mistral:latest"
# MODEL_NAME = "mistral-ft"

N_SAMPLES = 5 # number of runs for self-consistency
MAJORITY_TARGET = (N_SAMPLES // 2) + 1 # = 3 - to avoid unneccesary long runs

COT_PROMPT = f"""{SYSTEM_PROMPT}\n\n{USER_PROMPT}\n
Think step by step to determine the exact causal claim strength of each statement before making your prediction. Keep each step below strictly concise (1 short sentence per step):
- Scientific abstract analysis: Identify the main variables and the exact phrasing used to describe their relationship. Conclude with S(scientific abstract) = [0, 1, 2, or 3].
- Press release analysis: Identify the main variables and the exact phrasing used to describe their relationship. Conclude with S(press release) = [0, 1, 2, or 3].
- Comparison: Compare S(press release) against S(scientific abstract) using the rules above and explain how the press release shifts or preserves the causal claim.
End with exactly: Prediction: [exaggerates, same, or downplays]"""

# Used inside wrapper once majority is already decided
class EarlyStopVote(Exception):
    pass
# Early stopping with majority target on self-consistency
def stop_early(counts: Counter) -> bool:
    valid_total = sum(counts[prediction] for prediction in VALID_LABELS)
    max_valid = max((counts[prediction] for prediction in VALID_LABELS), default=0)

    # Majority vote reached for valid label
    if max_valid >= MAJORITY_TARGET:
        return True
    # At least 3 none and 1 valid 
    if counts["none"] >= 3 and valid_total >= 1:
        return True

    return False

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
    for label in VALID_LABELS:
        df[f"count_{label}"] = 0
    df["count_none"] = 0
    df["full_responses"] = ""

llm = OllamaLLM(model=MODEL_NAME)

# Track per-row samples, vote counts, and early-stop state across self-consistency
current_row_traces: list[str] = []
current_row_counts: Counter = Counter()
early_stopped: bool = False
_orig_generate = llm.generate

# record votes and skip remaining calls once early stop is triggered
def _recording_generate(*args, **kwargs):
    global early_stopped
    if early_stopped:
        return ""
    
    response = _orig_generate(*args, **kwargs)
    text = str(response)
    current_row_traces.append(text)
    current_row_counts[extract_prediction(text)] += 1

    if stop_early(current_row_counts):
        early_stopped = True

    return response

llm.generate = _recording_generate
sc = SelfConsistency(llm, n_samples=N_SAMPLES, temperature=0.3) # obviously can't do deterministic for multiple samples

for idx, row in df.iterrows():
    # Skip rows that have already been processed from checkpoints
    if str(row["prediction"]).strip() != "":
        continue

    current_row_traces.clear()
    current_row_counts.clear()
    early_stopped = False

    prompt = COT_PROMPT.format(
        abstract_conclusion=row["abstract_conclusion"],
        press_release_conclusion=row["press_release_conclusion"])
 
    _ = sc.run(prompt)

    traces = current_row_traces[:N_SAMPLES]
    counts = current_row_counts.copy()
    # Select the highest voted label, or "none" otherwise
    valid_counts = {label: counts[label] for label in VALID_LABELS if counts[label] > 0}
    prediction = max(valid_counts, key=valid_counts.get) if valid_counts else "none"

    df.at[idx, "prediction"] = prediction
    for label in VALID_LABELS:
        df.at[idx, f"count_{label}"] = counts[label]
    df.at[idx, "count_none"] = counts["none"]
    df.at[idx, "full_responses"] = json.dumps(traces, ensure_ascii=False)

    # Checkpoint every row to continue from in case interrupted
    df.to_csv(OUT_CSV, index=False,  encoding="utf-8")
    print(f"Row {idx} ({len(traces)}/{N_SAMPLES}) - predicted: {prediction}, actual: {row['exaggeration_label']}"
          f"Votes: {{downplays: {counts['downplays']}, same: {counts['same']}, exaggerates: {counts['exaggerates']}, none: {counts['none']}}}", flush=True)

valid_df = df[df["prediction"] != "none"]
print(f"Parsed: {len(valid_df)}/{len(df)} - Accuracy (unbalanced): {(valid_df['prediction'] == valid_df['exaggeration_label']).mean():.2f}")