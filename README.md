# Semantic Segmentation of Living Organisms

Pixel-level segmentation of plankton in ultra-high-resolution grayscale micrographs, built for a [Kaggle challenge](https://www.kaggle.com/competitions/3md4040-2025-challenge) during the 3rd-year Deep Learning course at **CentraleSupélec**.

**Result: Top 4 on the private leaderboard · graded 20/20 · F1 = 0.911**

---

## The challenge

Segment plankton at the pixel level in **~22,000 × 14,000 px** grayscale micrographs, from only **21 labelled training images** (2 unlabelled images for the private test set).

| Constraint | Impact on the approach |
|---|---|
| ~3% positive pixels (extreme imbalance) | Tversky loss + aggressive augmentation |
| 22k × 14k images | Tiling into 256 × 256 patches |
| Variable image sizes | Fixed-size patch pipeline, no resizing artefacts |
| Only 21 labelled images | Heavy augmentation + ensemble to limit overfitting |
| Noisy manual annotations | Imbalance-tolerant loss + ensemble smoothing |

## Results

| Model / Loss | Validation F1 | Kaggle Private F1 |
|---|---|---|
| UNet (ResNet34) + BCE | 0.824 | 0.819 |
| UNet++ (EfficientNet-B4) + Dice | 0.872 | 0.868 |
| UNet++ (EfficientNet-B4) + Tversky *(best single)* | 0.903 | 0.901 |
| **4-model ensemble** | **0.912** | **0.911** |

The ensemble adds **+1 pt F1** over the best single model by combining complementary CNN and Transformer backbones.

## Approach

**Pipeline engineering.** Tiling into 256 × 256 patches, YAML-driven configs, SLURM job submission, full reproducibility (seeded dataloaders, deterministic backend). Training accelerated with torch.compile + AMP mixed precision (**×1.8 speed-up, ~40% less memory**), all tracked on Weights & Biases.

**Hybrid CNN + ViT ensemble.** Models combine local precision (CNNs) and global context (Vision Transformers). All fine-tuned on an RTX 3090; most architectures come from [Segmentation Models PyTorch](https://smp.readthedocs.io/en/latest/models.html).

| Architecture | Backbone | Why |
|---|---|---|
| UNet++ *(main)* | EfficientNet-B4 | Nested dense skip connections refine fine-grained mask/image detail |
| SegFormer | MiT-B2 | Lightweight hierarchical ViT, multi-scale, no positional encoding needed |
| Swin-UNet | Swin-T | Shifted-window attention captures long-range context without saturating memory |
| UNet | RegNetY-32GF | Adds diversity to the ensemble |

**F1 optimisation.** Aggressive [Albumentations](https://albumentations.ai/) augmentation to fight imbalance; **Tversky loss (α=0.6, β=0.4)** retained over Dice. Dice is theoretically aligned with F1 but unstable at extreme imbalance, while Tversky penalises false negatives/positives asymmetrically (α > β favours recall) and gave consistently better F1 in practice. **Test-Time Augmentation** (flips/rotations averaged at inference) smooths random errors on sparse objects.

## Possible next steps

- Active-learning label refinement to reduce annotation noise
- Overlapping-patch voting / sliding-window inference for finer boundaries
- Larger ViT encoders (e.g. Swin-L) with more GPU memory

---

## Design choices

For more details on design choices and implementation decisions, see the [Wiki](https://gitlab.com/LazarePA/kaggle-segmenting-living-organisms/-/wikis/home).

## Usage

### Getting Started

1. Setting up the environment:

```bash
python3 -m venv $TMPDIR/venv
source $TMPDIR/venv/bin/activate
python -m pip install .
```

2. Run a training: ([config file example](docs/config_train_example.yml))

```bash
python -m torchtmpl.main train_yaml.yaml train
```

3. Continue training an already trained model: ([config file example](docs/config_train_continue_example.yml))

```bash
python -m torchtmpl.main train_continue_yaml.yaml train
```

4. Visualize the data and gain insights: ([config file example](docs/config_inference_example.yml))

```bash
python -m torchtmpl.main inference.yaml test
```

5. Create the submission.csv: ([config file example](docs/config_inference_example.yml))

```bash
python -m torchtmpl.main inference.yaml sub
```

6. Submit the submission.csv file:

```bash
kaggle competitions submit -c 3md4040-2025-challenge -f submission.csv -m "Message"
```

### Cluster experimentation

For running the code on a cluster, we provide an example script for starting an experimentation on a SLURM-based cluster. The script we provide is dedicated to a use on our clusters and you may need to adapt it to your setting. Then running the simulation can be as simple as:

1. Connect to the frontal with SSH ([Guide](https://dce.pages.centralesupelec.fr/03_connection/#using-visual-studio-code))

2. Commit your changes

3. Submit the job:

```bash
python3 submit-slurm.py train_yaml.yaml
```

## Project Structure

```plaintext
├── config.yaml
├── LICENSE
├── pyproject.toml
├── README.md
├── setup.py
├── submit-slurm.py
└── torchtmpl
    ├── data         # data management
    ├── __init__.py
    ├── main.py
    ├── models       # model management
    ├── optim
    └── utils
```

## Key Features

- **Ensemble learning** — inference aggregates several independently trained models (`sub()`).
- **Rich data pipeline** — heavy Albumentations-based transforms fight class imbalance and overfitting.
- **Test-Time Augmentation (TTA)** — optional flips / rotations improve F1 on sparse objects (`use_tta=True`).
- **Config-driven** — dataset paths, hyper-params, scheduler, loss are all YAML-controlled (see `config/`).
- **Weights & Biases** — automatic experiment tracking: training curves, confusion matrices, hardware metrics.
- **SLURM-ready** — `submit-slurm.py` submits a job in one line; logs, checkpoints and resuming are handled.
- **Fully reproducible** — seeded dataloaders, deterministic torch backend.
- **Torch Compile + AMP** — `torch.compile` and `amp_autocast` accelerate training while keeping mixed-precision stability.

## Infrastructure

Training and hyperparameter sweeps were executed on the **Data Centre d'Enseignement (DCE)** GPU cluster at CentraleSupélec.

> *J. Fix, S. Vialle, R. Hellequin, C. Mercier, P. Mercier, J.-B. Tavernier (2022).
> Feedback from a data center for education at CentraleSupélec engineering school.
> EduPar-22: 12th NSF/TCPP Workshop on Parallel and Distributed Computing Education.*

The DCE is funded by the Eurométropole de Metz, Région Grand Est, CentraleSupélec & its foundation, and the Conseil Départemental de Moselle.