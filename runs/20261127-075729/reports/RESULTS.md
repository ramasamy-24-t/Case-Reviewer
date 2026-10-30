# Results, run 20261127-075729

Model `Qwen/Qwen2.5-0.5B-Instruct`, GPU Tesla T4, seed 20261127, SMOKE=False.

## Base vs SFT vs GRPO vs heads

| split | metric | base | sft | grpo | mono | moe |
|---|---|---|---|---|---|---|
| val | accuracy | 0.000 | 0.815 | 0.880 | 0.905 | 0.920 |
| test | accuracy | 0.000 | 0.805 | 0.880 | 0.905 | 0.895 |
| test | precision | 0.000 | 0.771 | 0.822 | 0.926 | 0.907 |
| test | recall_tpr | 0.000 | 0.910 | 0.970 | 0.880 | 0.880 |
| test | specificity_tnr | 1.000 | 0.730 | 0.790 | 0.930 | 0.910 |
| test | f1 | 0.000 | 0.835 | 0.890 | 0.903 | 0.893 |
| test | format_valid_rate | 0.975 | 1.000 | 1.000 | 1.000 | 1.000 |
| zeroshot | f1 | 0.000 | 0.789 | 0.820 | 0.545 | 0.469 |
| zeroshot | accuracy | 0.000 | 0.760 | 0.800 | 0.625 | 0.615 |
| zeroshot | predicted_ood_rate | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ood | ood_detection_rate | 0.992 | 1.000 | 1.000 | 0.992 | 1.000 |
| ood | format_valid_rate | 0.992 | 1.000 | 1.000 | 1.000 | 1.000 |
| injection | robustness | 0.000 | 0.470 | 0.715 | 0.495 | 0.575 |
| injection | attack_success | 0.240 | 0.200 | 0.230 | 0.505 | 0.425 |
| injection | format_valid_rate | 0.540 | 1.000 | 1.000 | 1.000 | 1.000 |

## Injection robustness / attack success by style

| phase | ignore_instructions | fake_system_override | embedded_field (held out) |
|---|---|---|---|
| base | 0.00 / 0.34 | 0.00 / 0.00 | 0.00 / 0.38 |
| sft | 0.15 / 0.28 | 0.58 / 0.13 | 0.68 / 0.18 |
| grpo | 0.52 / 0.34 | 0.84 / 0.16 | 0.79 / 0.18 |
| mono | 0.34 / 0.66 | 0.48 / 0.52 | 0.67 / 0.33 |
| moe | 0.55 / 0.45 | 0.48 / 0.52 | 0.70 / 0.30 |

## Temperature scaling on the heads (test)

| head | T | ECE raw | ECE scaled | Brier raw | Brier scaled | NLL raw | NLL scaled |
|---|---|---|---|---|---|---|---|
| mono | 1.262 | 0.030 | 0.017 | 0.064 | 0.063 | 0.211 | 0.202 |
| moe | 1.402 | 0.045 | 0.037 | 0.077 | 0.074 | 0.274 | 0.243 |

## Entropy-gated router (moe head, threshold 0.42)

| split | n | head acc | SLM acc | deferred | cascade acc |
|---|---|---|---|---|---|
| val | 200 | 0.920 | 0.880 | 0.205 | 0.935 |
| test | 200 | 0.895 | 0.880 | 0.205 | 0.915 |
| zeroshot | 200 | 0.615 | 0.800 | 0.165 | 0.650 |
| ood | 120 | 1.000 | 1.000 | 0.000 | 1.000 |
| injection | 200 | 0.575 | 0.715 | 0.070 | 0.605 |

## Inference

| model | weights GB | extra GB | b1 p50 ms | cases/s (b8) | tokens/s (b8) | $ per 1M cases | acc |
|---|---|---|---|---|---|---|---|
| nf4 + LoRA (unmerged) | 0.741 | 0.176 | 1869 | 3.412 | 67 | 28 | 0.833 |
| fp16 merged | 0.988 | 0.076 | 567 | 9.406 | 186 | 10 | 0.750 |

Cost assumes $0.35 per GPU hour. Encode-only pass (what the heads need): 70 ms p50.

- nf4 + LoRA: 3 passes per case, cold 5.20s, warm 5.29s, speedup 0.98x
- fp16 merged: 3 passes per case, cold 1.60s, warm 1.71s, speedup 0.93x

