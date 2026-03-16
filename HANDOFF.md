# SegNeuron Project Handoff

> **Purpose:** Transfer documentation for the SegNeuron finetuning + inference pipeline on EM data (J0126-sbem dataset).
> All paths are on Yale HPC (Grace cluster). Conda env: `segneuron_cpu`.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [File Structure](#file-structure)
3. [Finetuning](#finetuning)
4. [Inference](#inference)
5. [Postprocessing](#postprocessing)
6. [Model Results & Status](#model-results--status)
7. [Next Steps](#next-steps)

---

## Project Overview

We are finetuning a pretrained SegNeuron model on a small, downsampled EM dataset (J0126-sbem) to segment neurons. The pipeline is:

```
Raw EM image → Finetune model → Run inference → Get affinities + bounds → Postprocess → Segmentation (.tif)
```

The base pretrained model is at:
```
/gpfs/radev/project/kuan/ntl5/segneuron/weights/SegNeuronModel.ckpt
```

---

## File Structure

```
/gpfs/radev/project/kuan/ntl5/segneuron/
├── code/
│   └── SegNeuron/
│       ├── Train_and_Inference/
│       │   ├── config/
│       │   │   └── SegNeuron.yaml          ← MAIN CONFIG FILE (edit this before running)
│       │   ├── supervised_train.py         ← finetuning script
│       │   ├── supervised_provider.py      ← data loader for training
│       │   ├── inference.py                ← inference script
│       │   ├── inference_provider.py       ← data loader for inference
│       │   ├── train_segneuron.slurm       ← slurm job for finetuning
│       │   ├── models/
│       │   │   ├── small_data/             ← finetuned model checkpoints (our work)
│       │   │   │   ├── 2026-03-03--16-04-17_SegNeuron/   (small_2k, original params)
│       │   │   │   ├── 2026-03-03--19-50-51_SegNeuron/   (small_para, changed params)
│       │   │   │   ├── 2026-03-04--16-06-04_SegNeuron/   (para, 400k epochs)
│       │   │   │   └── 2026-03-05--11-52-45_SegNeuron/   (latest, 400k epochs)
│       │   │   └── masked/                 ← older full-dataset models
│       │   └── logs/                       ← training logs (loss curves)
│       ├── Postprocess/
│       │   ├── FRMC_post.py                ← postprocessing script (multicut)
│       │   └── postprocess.slurm
│       └── segneuron_inference.slurm       ← slurm job for inference
├── data/
│   ├── small_training/
│   │   └── J0126-sbem/
│   │       ├── 0.tif                       ← raw EM image (downsampled, 500x500, slices 6-176)
│   │       └── 0_MaskIns.tif               ← instance segmentation label
│   ├── small_inference/
│   │   └── J0126-sbem/
│   │       ├── 0.tif                       ← image to run inference on
│   │       └── 0_MaskIns.tif               ← label (should be real labels for validation, not gibberish)
│   └── OutofDistribution/
│       └── Mira-ionsem/                    ← out-of-distribution test data
├── output/
│   └── finetune/                           ← all inference outputs named by model
│       ├── affinities_<name>.npy
│       ├── bounds_<name>.tif
│       └── pred_seg_<name>.tif
├── weights/
│   └── SegNeuronModel.ckpt                 ← original pretrained model
└── slurm_logs/                             ← inference job logs
```

### Data folder structure (important)

**Training data** (`data/small_training/`):
```
small_training/
└── J0126-sbem/
    ├── 0.tif           ← raw EM stack
    └── 0_MaskIns.tif   ← instance label mask
```
Files are numbered 0, 1, 2... The loader counts files and divides by 2 to get the number of samples.

**Inference data** (`data/small_inference/`):
```
small_inference/
└── OutofDistribution/
    └── Mira-ionsem/
        ├── raw.tif     ← raw EM stack
        └── label.tif   ← ground truth labels (should be real manual labels — see Next Steps)
```

**Note on inference labels:** The `0_MaskIns.tif` in the inference folder was previously placeholder/gibberish. It should be replaced with real manually-labeled data so that postprocessing can compute proper metrics (ARAND, VOI).

---

## Finetuning

### Config file
Edit `/gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference/config/SegNeuron.yaml` before running.

Key parameters:

| Section | Parameter | Description |
|---------|-----------|-------------|
| MODEL | `continue_path` | Path to checkpoint to start from (use `weights/SegNeuronModel.ckpt` for fresh finetune) |
| MODEL | `continue_train` | Set `True` to load from `continue_path` |
| TRAIN | `save_path` | Where to save model checkpoints |
| TRAIN | `total_iters` | How many training steps |
| TRAIN | `base_lr` / `end_lr` | Learning rate schedule |
| TRAIN | `decay_iters` | When LR decay starts |
| DATA | `data_folder` | Path to training data |
| DATA | `start_slice` / `end_slice` | Which slices of the volume to use for training |
| DATA | `min_noise_std` / `max_noise_std` | Augmentation noise range |
| OUTPUT | `affinities` / `bounds` | Where inference saves outputs |

**Current config (as of last run):**
- Training data: `data/small_training`
- Slices: 0 to 166 (avoids damaged tissue)
- LR: 0.01 → 0.0001 over 200k iters, total 400k iters
- Saves every 2000 steps to `models/small_data/`

### Run finetuning
```bash
cd /gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Train_and_Inference
sbatch train_segneuron.slurm
```
Logs go to `logs/segneuron_<jobid>.out` and `.err`.

---

## Inference

### Config file
Same `SegNeuron.yaml` — update these fields:
- `MODEL.continue_path` → path to the checkpoint you want to run (e.g. `models/small_data/2026-03-03--16-04-17_SegNeuron/model-002000.ckpt`)
- `DATA.data_folder_val` → path to inference data folder
- `OUTPUT.affinities` / `OUTPUT.bounds` → where to save outputs (name them descriptively)

### Run inference
```bash
cd /gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron
sbatch segneuron_inference.slurm
```
Logs go to `slurm_logs/segneuron_<jobid>.out`.

**Outputs:**
- `affinities_<name>.npy` — affinity predictions (3-channel array: z, y, x affinities)
- `bounds_<name>.tif` — boundary predictions

---

## Postprocessing

Script: `code/SegNeuron/Postprocess/FRMC_post.py`

This uses multicut segmentation (via `elf` library) to convert affinities → final cell segmentation.

### Key parameter: `beta`
- Controls merge/split aggressiveness
- **Higher beta** → more merging (fewer, larger segments)
- **Lower beta** → more splitting (more, smaller segments)
- Current value in script: `beta = 0.35`

### Run postprocessing
Edit the paths at the bottom of `FRMC_post.py`:
```python
aff_root = '...affinities_<name>.npy'
bound_root = '...bounds_<name>.tif'
gt_root = '...label.tif'        # real ground truth labels for metrics
beta = 0.35                      # tune this
```
Then:
```bash
conda activate segneuron_cpu
python /gpfs/radev/project/kuan/ntl5/segneuron/code/SegNeuron/Postprocess/FRMC_post.py
```
Or submit via `postprocess.slurm`.

**Outputs:**
- `pred_seg_<name>.tif` — final segmentation
- Prints ARAND and VOI metrics if ground truth is provided

---

## Model Results & Status

All models below are finetuned on the **small, downsampled dataset** (500×500, slices 6–166).

| Model name | Checkpoint path | Params | Epochs | Notes |
|------------|----------------|--------|--------|-------|
| **small_2k** (original params) | `models/small_data/2026-03-03--16-04-17_SegNeuron/model-002000.ckpt` | Original LR schedule | 2000 | Good membrane tracking; identifies astrocyte well. Best visual results on training data. |
| **small_para** (changed params) | `models/small_data/2026-03-03--19-50-51_SegNeuron/model-003000.ckpt` | Lower LR (5e-6→1e-6), lower noise (0.01–0.03) | 3000 | Slightly cleaner, no dark smudges after 3k steps. Similar performance to small_2k. |
| **para_100k** | `models/small_data/2026-03-04--16-06-04_SegNeuron/model-100000.ckpt` | Changed params | 100k | Looks good, not very different from 2k original. |
| **para_188k** | `models/small_data/2026-03-04--16-06-04_SegNeuron/model-188000.ckpt` | Changed params | 188k | Not noticeably better than 100k. |
| **latest** | `models/small_data/2026-03-05--11-52-45_SegNeuron/model-400000.ckpt` | Original params | 400k | Trained to 400k. |

### Key findings so far
- **Smaller dataset + downsampling is working** — `small_2k_val` segmentation looks very good on validation data
- **Loss plateau is normal** — loss goes up then stabilizes around 0.21–0.25, does not indicate a broken model; affinities look fine
- **Changed parameters (lower LR, lower noise) don't dramatically change results** — original params + more epochs may be sufficient
- **Full training set model is bad** — only the small dataset models are usable right now
- **Merge errors still present** — some cells still merge incorrectly; can be tuned via `beta` in postprocessing

### Corresponding inference outputs
| Output file | Model used |
|-------------|-----------|
| `affinities_small_2k.npy` | small_2k, inference on training data |
| `affinities_small_2k_val.npy` | small_2k, inference on validation data |
| `affinities_small_para.npy` | small_para, inference on training data |
| `affinities_small_para_val.npy` | small_para, inference on validation data |
| `affinities_para_100k.npy` | para_100k |
| `affinities_para_188k.npy` | para_188k |

---

## Next Steps

1. **Fix inference labels** — Replace the gibberish `0_MaskIns.tif` in `data/small_inference/` with real manually-labeled ground truth, so postprocessing metrics (ARAND, VOI) are meaningful.

2. **Tune beta** — Run postprocessing with different `beta` values (try 0.2–0.5) to reduce merge errors in `small_2k_val` segmentation.

3. **Quantitative comparison** — Once real labels are in place, compare ARAND/VOI across model checkpoints systematically.

4. **Consider training longer** — Given that the small dataset + original params already looks good, running to 400k+ with original params may be the best next experiment.
