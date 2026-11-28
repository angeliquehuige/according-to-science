# According to Science: Can LLMs Detect Misrepresentation in Science Reporting?

This repository contains the code, prompts, evaluation notebook, and results for detecting whether a scientific press release conclusion `downplays`, accurately represents (`same`), or `exaggerates` the causal claim strength of its paired scientific abstract conclusion.

Built on the [`copenlu/scientific-exaggeration-detection`](https://huggingface.co/datasets/copenlu/scientific-exaggeration-detection) benchmark (Wright & Augenstein, 2021), this project evaluates `Mistral-7B-Instruct-v0.3` served locally via Ollama across a controlled $2 \times 2$ experimental design comparing prompting ptrategy (zero-shot vs. Chain-of-Thought + self-consistency) and model adaptation (base vs. QLoRA fine-tuned).

## Experimental design

All four conditions use the same causal claim strength scoring ($S \in \{0, 1, 2, 3\}$: *No relationship*, *Correlation*, *Conditional causation*, *Causation*) and are evaluated via Ollama so runtime, quantization, and output parsing are identical across runs:

- C1 (`base_zeroshot`): base Mistral + zero-shot prompting
- C2 (`base_CoT`):  base Mistral + CoT prompting with self-consistency
- C3 (`ft_zeroshot`): QLoRA fine-tuned Mistral + zero-shot prompting
- C4 (`ft_CoT`): QLoRA fine-tuned Mistral + CoT prompting with self-consistency


## Repository structure

```text
according-to-science/
├── README.md
├── prompts.py                    # SYSTEM_PROMPT and USER_PROMPT templates
├── finetune.py                   # QLoRA fine-tuning on balanced train data
├── merge_for_ollama.py           # Merges LoRA adapter into base Mistral-7B for Ollama use
├── zeroshot.py                   # Runs zero-shot conditions C1 & C3
├── cot.py                        # Runs CoT conditions C2 & C4
├── rerun_missed.py               # Resets "none" rows in result CSVs so they can be re-run
├── evaluation.ipynb              # Evaluation of results with metrics and plots
└── results/...                   # CSV with results of all four conditions
```

## Setup & installation

- Create and activate a virtual environment, then install the required dependencies: 

    `torch pandas datasets transformers peft trl bitsandbytes scikit-learn matplotlib seaborn`
- For CUDA fine-tuning in `finetune.py`, install PyTorch and set up usage of `mistralai/Mistral-7B-Instruct-v0.3` on Hugging Face via `huggingface-cli login`
- Install Ollama and pull the Mistral-7B model


## Fine-tuning

### QLoRA fine-tuning (`finetune.py`)
Fine-tuning of the base Mistral-7B model using QLoRA on a class-balanced subset of `train.jsonl` alongside claim strength supervision.

```bash
python finetune.py
```
This saves the trained adapter to `./mistral-ft`.

### Merge & import model into Ollama (`merge_for_ollama.py`)
To evaluate the fine-tuned model under the exact same Ollama setup as the base model:

1. Merge the adapter into the base model weights
   ```bash
   python merge_for_ollama.py
   ```
   This saves the merged Hugging Face checkpoint to `./mistral-ft-merged`.

2. Convert the merged model to GGUF (via `llama.cpp`'s gguf package
   ```bash
   pip install "git+https://github.com/ggml-org/llama.cpp.git#subdirectory=gguf-py"
   python -m gguf.scripts.convert_hf_to_gguf ./mistral-ft-merged --outfile mistral-ft.gguf --outtype f16
   ```

3. Register the finetuned model in Ollama using `Modelfile`
   ```bash
   ollama create mistral-ft -f Modelfile
   ```

## Experiment

### Run (`zeroshot.py` & `cot.py`)
Both files scripts include checkpointing and resuming if interrupted. 
Uncomment the target `OUT_CSV` and `MODEL_NAME` lines at the top of each script, depending on the conditions you are running (base or fine-tuned)

```bash
# zero-shot conditions (C1: base, C3: fine-tuned)
python zeroshot.py

# CoT conditions (C2: base, C4: fine-tuned)
python cot.py
```

### Optional: re-run missed predictions (`rerun_missed.py`)
Token/context window limits may cause "none" predictions. If you want to retry those rows, you can reset their labels and rerun the experiments. 

```bash
python rerun_missed.py
```

Then repeat the step above to rerun the experiments. It will resume from checkpoints. 

## Evaluate (`evaluation.ipynb`)
Open `evaluation.ipynb` to reproduce/view evaluation