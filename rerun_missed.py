import pandas as pd

# Results files to check for failed ("none") predictions
CSV_FILES = [
    "results/base_zeroshot_results.csv",
    "results/base_CoT_results.csv",
    "results/ft_zeroshot_results.csv",
    "results/ft_CoT_results.csv",
]

VOTE_COLS = ["count_exaggerates", "count_same", "count_downplays", "count_none"]

for path in CSV_FILES:
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8")
    missed = df["prediction"].astype(str).str.strip().str.lower() == "none"

    if missed.any():
        df.loc[missed, "prediction"] = ""
        if "full_responses" in df.columns:
            df.loc[missed, "full_responses"] = ""
        # Reset vote count columns if present
        for col in VOTE_COLS:
            if col in df.columns:
                df.loc[missed, col] = 0
        df.to_csv(path, index=False, encoding="utf-8")

    print(f"{path}: reset {int(missed.sum())} rows - {df.index[missed].tolist()}")