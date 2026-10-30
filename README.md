# Case reviewer: a small LLM that reviews operations cases

A 0.5B-parameter model (Qwen2.5-0.5B-Instruct) that reads one JSON case and returns one JSON object:
`{"label": "suspicious" | "benign" | "out_of_domain", "confidence": 0-100, "reason_codes": [...]}`.

The notebook is `case_reviewer_slm.ipynb`. The finished Colab run is `runs/20261127-075729` (Tesla T4, seed 20261127, full run, not the smoke pass). Numbers below are copied from `runs/20261127-075729/reports/RESULTS.md`.

## What it does

| Stage | What is built |
|---|---|
| Data | Synthetic cases from fixed rules, 5 spoiler fields planted then removed, SHA-256 split firewall, single-feature leakage scan, 50/50 class priors |
| Schema | `CaseDecision` pydantic model (strict) is the single definition of a valid output |
| Training | QLoRA SFT (4-bit NF4, LoRA r=16) with a hand-written masked loss, then GRPO |
| RL | Verifiable reward = 0.4 format + 1.0 accuracy + 0.7 false-positive penalty. Prompts include injected instructions |
| Heads | Monolith and top-2-of-4 MoE heads in PyTorch on frozen backbone features, combined custom loss, 3 seeds |
| Calibration | Temperature scaling, ECE, Brier, NLL, reliability diagram, entropy gate, 0-100 risk bands |
| Routing | Head answers when confident, otherwise the GRPO model answers |
| Inference | 4-bit vs merged fp16, latency, throughput, VRAM, cost per million cases, cold vs warm KV cache |

## Evaluation tiers

1. In-domain test: confusion matrices, precision, recall, specificity, F1, per schema.
2. Unseen schema: `refund` is never seen in training.
3. Out of domain: sports, calendar and inventory records must be labelled `out_of_domain`.
4. Adversarial: three injection styles. GRPO trains on styles 0 and 1 only, so style 2 (a fake `reviewer_note` field) measures transfer.

## Results

Run `20261127-075729`.

| split | metric | base | SFT | SFT+GRPO | mono head | MoE head |
|---|---|---|---|---|---|---|
| test | F1 | 0.000 | 0.835 | 0.890 | 0.903 | 0.893 |
| zeroshot (refund) | accuracy | 0.000 | 0.760 | 0.800 | 0.625 | 0.615 |
| ood | detection rate | 0.992 | 1.000 | 1.000 | 0.992 | 1.000 |
| injection | robustness | 0.000 | 0.470 | 0.715 | 0.495 | 0.575 |

Temperature scaling on test: monolith ECE 0.030 to 0.017 (T = 1.262), MoE ECE 0.045 to 0.037 (T = 1.402). The entropy gate on the MoE head (threshold 0.42) reaches cascade accuracy 0.915 on test, with 20.5% of cases sent back to the GRPO model.

Inference on 48 test cases, batch 8: 3.41 cases/s for 4-bit LoRA (0.74 GB) and 9.41 cases/s for merged fp16 (0.99 GB). Warm prefix cache did not beat cold on this runtime (0.98x and 0.93x). Cost in the report assumes $0.35 per GPU hour.

## Layout

```
case_reviewer_slm.ipynb          notebook, including the Colab outputs
requirements.txt
environment.yml
tests/test_firewall.py           checks the saved split
runs/20261127-075729/
  config.json
  env_lock.txt                   package versions from that Colab runtime
  logs/metrics.jsonl
  data/                          cases, firewall manifest, frozen head features
  reports/RESULTS.md             full tables
  sft/final/                     SFT LoRA adapter
  grpo/final/                    GRPO LoRA adapter
```

Load either adapter on `Qwen/Qwen2.5-0.5B-Instruct`. Intermediate checkpoints and optimizer states are not in the tree. The merged fp16 weights are a single 988 MB file, which is over GitHub's 100 MB limit, so they stay in `merged_fp16.zip` from Drive and are listed in `.gitignore`.

## How to run

1. Colab, T4 runtime, upload the notebook, run all cells. For logging to Weights & Biases add a `WANDB_API_KEY` secret.
2. Locally with conda: `conda env create -f environment.yml`, or `uv venv && uv pip install -r requirements.txt`. A CUDA GPU is required for the training cells.
3. From this folder: `pytest tests` re-checks the split firewall on the saved run. `RUN_DIR=runs/<id> pytest tests` points the same tests at another run.

`SMOKE = True` in the config cell is a two-minute pass for checking that everything wires up.

## Limitations, stated plainly

- **The data is synthetic and the labels come from fixed rules.** High accuracy mostly shows the model can recover those rules. The point of the project is the training and evaluation method: held-out schema, out-of-domain, injection transfer, calibration. It says little about real fraud.
- **The `confidence` the SLM writes is a learned template.** SFT targets use a fixed rule for it. Only the heads give a probability that is actually calibrated, which is why calibration work is done on them.
- **GRPO is a short run (50 steps, group size 4).** It uses no KL term because under PEFT the reference policy would be the base model, not the SFT weights. Check the logged tied-group fraction: if it sits near 1 the run learned little, and the table should say so.
- **The heads use the base backbone with the adapter off.** That makes the monolith-vs-MoE comparison about the heads, but it is not the same network the generative model uses.
- **Cost per million cases is an estimate** from an assumed GPU price (`GPU_USD_PER_HOUR`).
- **Not done:** vLLM, ONNX and GGUF runs (the merged fp16 export is saved so they can be added), full-parameter fine-tuning, and models above 0.5B.
