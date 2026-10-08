# akida_v2: the landability model on Akida v2 (simulation)

> **Answers:** what this folder is, how to run it, and where to read more.
> **Read if:** you want to try the v2 features (8-bit, new activations, skip connections). The v1 pipeline is in [../pipeline/](../pipeline/README.md) and is untouched by this folder.
> **Status:** 2026-10-08, rounds 1 + 2 done (13 runs; best `v2_context`). Simulation only: no v2 board is needed or used.

Same task as v1: one 256×256 lunar crop in, a 16×16 "safe to land" grid out. Here the models are
built, quantized and converted for **Akida v2**, then scored in BrainChip's bit-accurate
simulator, on exactly the same data and robustness sets as v1.

## Documentation

| # | document | answers |
|---|---|---|
| 1 | [What v2 changes](docs/1_what_v2_changes.md) | which v1 limits are gone, which new features could help us, what the code changes, what we verified |
| 2 | [Experiments](docs/2_experiments.md) | which runs exist, what each one tests, how to judge them |
| 3 | [**Results**](docs/3_results.md) | every v2 score next to the v1 baseline (the only place v2 numbers are kept) |

## Layout

```
akida_v2/
├── landing_v2/         only what differs from v1
│   ├── config.py         V2Config = v1 Config + activation, bits, res_blocks, skip32
│   ├── model.py          the v2 network (split separable convs, new activations, skips)
│   └── akida_tools.py    v2 quantize -> convert, fit report on virtual IPv2 devices
├── train.py            float -> ptq -> qat -> akida (v2 simulator) -> robustness evaluation
├── analysis/fit_probe.py   which v2 candidates map onto which virtual v2 device
├── setup/              wsl_run.sh (same env as v1), queue_v2.sh (the experiments)
└── runs/<run>/         config, history, results.json, model.fbz (weights local only)
```

Data loading, augmentation, metrics and the robustness evaluation are **imported** from
`../pipeline/landing/`, not copied. Changes there apply here too.

## Run

Same environment and data cache as v1 (`~/.venvs/akida-gpu`, `python prepare_data.py` and
`python precompute_relit.py` in `pipeline/`, once).

```bash
cd akida_v2
source ~/.venvs/akida-gpu/bin/activate
python train.py --quick                                         # 6-minute smoke test of every stage
python train.py --run-name v2_port                              # v1 network, v2 layers, 4 bit, ReLU6
python train.py --run-name v2_gelu --bits 8 --activation gelu   # 8 bit + GELU
python train.py --run-name v2_res --bits 8 --extra-blocks --res-blocks 6 [--skip32 64]
python train.py -h                                              # all options
bash setup/queue_v2.sh; bash setup/queue_v2b.sh                 # all experiments of docs/2 (≈ 5-6 h)
python ../pipeline/evaluate.py --out runs/stress_eval.json runs/v2_res   # re-score (v2 models work too)
```

Options beyond v1: `--bits 4|8`, `--activation relu6|relu|gelu|silu|leaky`,
`--res-blocks N` (residual blocks at 16×16), `--res-type res|invres` with `--res-kernel 3|5|7` and
`--res-expand E` (ConvNeXt-like blocks), `--skip32 C` (32×32 shortcut with C channels),
`--context` (coarse-context branch with `DepthwiseConv2DTranspose`), `--stem-kernel 3|5|7`.
Round-2 experiments: `bash setup/queue_v2c.sh`.
