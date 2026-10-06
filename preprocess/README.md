# Preprocessing: augmented training datasets

Builds augmented copies of the training set that `reference_pipeline/train.py` can use directly.

- [rotation/](rotation/README.md): light from every **direction** (the test set has random camera roll).
- [relight/](relight/README.md): optional, simulates a lower **sun** (test sun 4–10° vs training 10–30°).

## Setup

**1. Environment** with TensorFlow 2.19 and the Akida tools. Linux / WSL2:

```bash
bash reference_pipeline/setup/setup_wsl.sh && source ~/.venvs/akida-gpu/bin/activate
```

Akida has no macOS build. On a Mac, use a Linux container instead (Docker Desktop):

```dockerfile
FROM python:3.11-slim
RUN pip install --no-cache-dir tensorflow~=2.19.0 tf_keras~=2.19.0 akida==2.19.3 cnn2snn==2.19.3 \
    quantizeml~=1.2.5 numpy pandas scipy scikit-learn matplotlib tqdm
WORKDIR /work
```

```bash
docker build -t selene-akida .
docker run -it --rm -v "$PWD":/work -w /work selene-akida bash     # from the folder above MNH26LLA
```

Give Docker at least 12 GB of memory (Settings → Resources): `train.py` loads the whole training
set several times over.

**2. Paths** (environment variables read by `reference_pipeline/landing/config.py`):

| variable | what | example |
|---|---|---|
| `LANDING_DATA` | **required**: the raw release, the folder containing `train/` and `val/` | `export LANDING_DATA=$PWD/MNH26LLA/mnh26lla_dataset/dataset/release_v4` |
| `LANDING_CACHE` | optional: the pipeline's own cache, default `~/.cache/landing/selene_v4`. Datasets built here go **next to it**, in `<cache>/rotation/` and `<cache>/relight/` | `export LANDING_CACHE=$PWD/.cache/landing/selene_v4` |

`<cache>` below means the folder containing `LANDING_CACHE` (`~/.cache/landing` by default).
Built datasets are local files and are never committed.

## Producing the datasets

Run from the `MNH26LLA` folder, in this order:

| step | command | produces | needs first |
|---|---|---|---|
| 1 | `python -m preprocess.rotation.build_base` | `rotation/base/`: 4 simple rotations, train-ready | the raw data (`LANDING_DATA`) |
| 2 | `python -m preprocess.rotation.build_extension --versions 2` | `rotation/ext_arbitrary/`: arbitrary-angle crops, both label sets; **not** train-ready on its own | the raw data |
| 3 | `python -m preprocess.rotation.compose --rule strict`<br>`python -m preprocess.rotation.compose --rule soft75` | `rotation/combined/base_strict/` and `rotation/combined/base_soft75/`, train-ready | steps 1 and 2 |
| 4 (optional) | `python -m preprocess.relight.build --source <any train-ready dataset>` | `relight/<name>_relit/`, train-ready | any dataset from step 1 or 3 |

Steps 1 and 2 are independent; step 3 needs both. Step 4 works on top of whichever dataset you
want to relight, e.g. `--source <cache>/rotation/combined/base_soft75`.

That gives up to six train-ready datasets: `base`, `base_strict`, `base_soft75`, and a relit
version of any of them.

## Training on one

From `reference_pipeline/`; point `LANDING_CACHE` at the dataset, and use `--augment none` because
the augmentation is already in the data:

```bash
LANDING_CACHE=<cache>/rotation/combined/base_soft75 python train.py --run-name rot_soft75 --augment none
```

Every dataset includes the normal, unaugmented val set. Val has the same sun and camera roll as
training, so it can't show whether these augmentations help on the test set.
