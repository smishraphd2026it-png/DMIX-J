# DMIX-J

Implementation of **DMIX-J: Unsupervised Hyperspectral Band Selection via Group-Constrained Spectral–Spatial Reconstruction**
(manuscript submitted to the *Journal of Applied Remote Sensing*).

DMIX-J (Deep Mixing with Joint Optimization) selects a fixed number *k* of original spectral bands without class labels.

- **Grouped selection.** The retained spectral sequence is split into *k* contiguous groups. Scene-level trainable band logits pass through a group-wise Gumbel straight-through mask, which keeps exactly one band per group.
- **DMIX decoder.** A 1×1 spectral-mixing convolution followed by two residual 3×3 spatial blocks reconstructs the full 8×8 patch from the selected bands only.
- **Objective.** Training minimises a normalised mean-plus-tail (CVaR<sub>0.95</sub>) objective. It combines a spectral reconstruction error with a local spatial-difference error.
- **Loss scales.** The four normalisation constants are fixed by a calibration procedure that uses a separate 3D convolutional autoencoder.
- **Checkpoint selection.** A decoder-independent ridge monitor on held-out image rows chooses the checkpoint.
- **Final bands.** The deployed subset is the deterministic per-group argmax of the logits.
- **Evaluation.** Selected bands are evaluated with an RBF SVM and with edge-preserving filtering (EPF-G-g), reporting OA, AA and Cohen's κ.

## Repository layout

```
dmixj/            data.py (datasets, fitting patches, partitions), model.py (selector, DMIX, 3D CAE),
                  objective.py (loss, calibration), monitor.py (ridge monitor), train.py, evaluate.py
scripts/          train_select.py, evaluate.py, reproduce.py
configs/          experiment.json            settings, dataset definitions, file and partition checksums
                  scales/<dataset>/*.json    frozen loss-scale constants for every budget and variant
                  frozen_selections.json     selected bands of every reported run
checkpoints/      calibration_cae_<dataset>_seed42.pt   fixed calibration autoencoders (CAE weights only)
tests/            synthetic-input smoke tests
```

## Installation

You need Python 3.10 or newer and PyTorch 2.x. The reported experiments used:
- Python 3.12.10
- PyTorch 2.11.0 with CUDA 13.0, on an NVIDIA GeForce RTX 5070 Laptop GPU
- NumPy 2.4.3, SciPy 1.17.1, scikit-learn 1.8.0

```bash
git clone https://github.com/smishraphd2026it-png/DMIX-J.git
cd DMIX-J
pip install torch            # choose the build for your CUDA version from pytorch.org
pip install -r requirements.txt
python -m pytest -q tests    # synthetic smoke tests, no data needed
```

## Datasets

The datasets are not redistributed. Download them from the original sources and place them as follows:

```
data/
  IndianPines/19920612_AVIRIS_IndianPine_Site3.tif        220-channel AVIRIS image (Purdue)
  IndianPines/19920612_AVIRIS_IndianPine_Site3_gr.tif     ground reference (Purdue Site 3 reference files)
  PaviaU/PaviaU.mat
  PaviaU/PaviaU_gt.mat
  Salinas/Salinas_corrected.mat
  Salinas/Salinas_gt.mat
```

**Indian Pines**
- Source: Purdue University Research Repository, <https://doi.org/10.4231/R7RX991C> (<https://purr.purdue.edu/publications/1947/1>).
- Use the 220-channel image and the ground-reference TIFF from the Site 3 project and ground-reference files.
- Channels 1–3, 103–112, 148–165 and 217–220 are removed in code, leaving 185 bands.

**Pavia University and Salinas**
- Source: Hyperspectral Remote Sensing Scenes collection, <https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes>.
- Pavia University uses 103 bands. Salinas uses the corrected 204-band cube.

**Checksums.** The SHA-256 checksums of the files used in the reported experiments are listed in `configs/experiment.json`. A mismatch produces a warning, or an error when `strict=True`.

**Classifier partitions.** The partitions are regenerated deterministically from the ground truth: 10% of each class per partition seed (42, 123, 2024, 3407, 777). The evaluation scripts check them against the stored digests.

## Training and band selection

```bash
# primary budgets (IP 15, PaviaU 10, Salinas 15), selector seeds 42, 123, 2024
python scripts/train_select.py --dataset IP
python scripts/train_select.py --dataset PaviaU
python scripts/train_select.py --dataset Salinas

# another budget, or a single seed
python scripts/train_select.py --dataset IP --k 25 --seeds 42
```

**What a run produces.** Each run writes `runs/<dataset>/DMIX-J_k<k>_seed<seed>/`, containing:
- `selection.json`, with the selected 0-based retained-band indices
- `chosen.pt`, the retained checkpoint
- `history.json`

**Training settings.**
- 100 epochs, batch size 32
- Adam with learning rate 10⁻⁴ and cosine decay to 10⁻⁵
- Temperature annealed from 1 to 0.1 over epochs 1–80
- Monitor checked every 5 epochs from epoch 30

**Loss scales.** These are read from `configs/scales`. Pass `--recalibrate` to recompute them from the calibration autoencoders in `checkpoints/`.

## SVM and EPF evaluation

```bash
# subsets produced by train_select.py
python scripts/evaluate.py --dataset IP --selection runs/IP/DMIX-J_k15_seed*/selection.json --out results/IP_k15.json

# any subset, or the all-band reference
python scripts/evaluate.py --dataset PaviaU --bands 3,16,25,39,47,57,67,81,86,96
python scripts/evaluate.py --dataset Salinas --all-bands
```

**SVM classifier.**
- Features are scaled to [−1, 1] with min-max scaling, and classification is one-against-all.
- Hyperparameters come from a five-fold grid search on the training pixels only: C ∈ {10⁻², …, 10⁴} and γ ∈ {2⁻³, …, 2⁴}.

**EPF-G-g.** The hard SVM class maps are guided-filtered (radius 3, ε = 0.01). The guide is the first principal component of the scaled selected features.

**Reported metrics.**
- OA, AA and κ on the test pixels.
- These are averaged over the five partitions within each selector seed, and then over the three selector seeds.

## Reproducing the reported experiment configurations

```bash
# reported subsets (configs/frozen_selections.json): classification only, CPU
python scripts/reproduce.py --stage frozen --dataset IP --family primary
python scripts/reproduce.py --stage frozen --dataset IP --family budgets      # k = 10–15, 20, ..., 50
python scripts/reproduce.py --stage frozen --dataset IP --family ablations    # matched variants
python scripts/reproduce.py --stage evaluate --dataset IP --family all_bands

# full retraining of a family, then its evaluation
python scripts/reproduce.py --stage train --dataset IP --family budgets
python scripts/reproduce.py --stage evaluate --dataset IP --family budgets
```

**Matched variants (`--variant` in `train_select.py`):**
- `no_spatial`: spatial-difference term removed
- `no_tail`: CVaR term removed
- `cae3d_decoder`: freshly initialised 3D convolutional autoencoder instead of DMIX
- `article_schedule`: Adam 10⁻³, decayed by 90% every 5 epochs

## Reproducibility notes

**What was verified against the original experiment code.** This release was checked against the code that produced the reported results:
- identical normalised cubes, fitting patches and classifier partitions;
- identical initialisation;
- identical loss and gradients;
- identical monitor scores of the retained checkpoints;
- an identical selected subset after the first five training epochs on the original GPU.

**Hardware and software can change selected bands.** Training uses deterministic PyTorch/cuDNN settings and a CUDA Gumbel-noise generator. A different GPU, driver, CUDA or PyTorch version, or CPU execution can still change floating-point results, and with them the selected subsets.

**The SVM grid search is CPU-bound and slow.** It takes 56 grid points × 5 folds for each partition. The bands reported in the manuscript are in `configs/frozen_selections.json`, so the classification results can be checked without retraining.

**Indian Pines reference counts differ from the cited comparison work.** The Indian Pines ground reference is the Purdue Site 3 file. Its class counts (for example, 234 Corn pixels) differ from the counts in the cited comparison work.

## Citation

```
S. Mishra, "DMIX-J: Unsupervised Hyperspectral Band Selection via Group-Constrained
Spectral-Spatial Reconstruction," manuscript submitted to the Journal of Applied Remote Sensing.
```
