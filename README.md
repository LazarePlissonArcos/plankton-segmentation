# Semantic Segmentation of Living Organisms

## About
This repository contains the solution we built during our 3rd-year Deep Learning course at **CentraleSupélec** (graded **20 / 20**).

It was developed for a [Kaggle challenge](https://www.kaggle.com/competitions/3md4040-2025-challenge).  
The goal is pixel-level detection of plankton in ultra-high-resolution grayscale micrographs (~22 000 × 14 000 px).

### Training setup & model search
Most of our fine-tuning was done using models from [**Segmentation-Models-PyTorch**](https://smp.readthedocs.io/en/latest/models.html).

I trained both CNN and Vision Transformers models. 
After extensive hyper-parameter sweeps here are some of the best performing models:

- **Unet++ · EfficientNet-B4 encoder** (main model)
- **Unet · RegNetY-32GF encoder**
- **SegFormer · MiT-B2 backbone**
- **Swin-UNet · Swin-T backbone**

All experiments were run on the **CentraleSupélec HPC cluster** (SLURM, NVIDIA RTX 3090), with configs reproducible via the YAML files in `config/`.

## Key Features
- **Ensemble learning** Inference aggregates several independently trained models (`sub()`).
- **Rich data pipeline** Heavy Albumentations-based transforms fight class imbalance and overfitting.
- **Test-Time Augmentation (TTA)** Optional flips / rotations improve F1 on sparse objects (`use_tta=True`).
- **Config-driven** Everything—dataset paths, hyper-params, scheduler, loss—is YAML-controlled (see `config/`).
- **Weights & Biases** Automatic experiment tracking: training curves, confusion matrices, hardware metrics.
- **SLURM-ready** `submit-slurm.py` submits a job in one line; logs, checkpoints and resuming are handled.
- **Fully reproducible** Seeded dataloaders, deterministic torch backend.
- **Torch Compile + AMP** `torch.compile` and `amp_autocast` accelerate training while keeping mixed-precision stability.  

## Projet Choices
For more details on design choices and implementation decisions, see the [Wiki](https://gitlab-student.centralesupelec.fr/margaux.blondel/kaggle-segmenting-living-organisms/-/wikis/home).

## Usage

### Getting Started

1. Setting up the environment :

```bash
python3 -m venv $TMPDIR/venv
source $TMPDIR/venv/bin/activate
python -m pip install .
```

2. Run a training : ([config file example](docs/config_train_example.yml))

```bash
python -m torchtmpl.main train_yaml.yaml train
```

3. Continue training an already trained model : ([config file example](docs/config_train_continue_example.yml))

```bash
python -m torchtmpl.main train_continue_yaml.yaml train
```

4. Visualize the data and gain insights: ([config file example](docs/config_inference_example.yml))

```bash
python -m torchtmpl.main inference.yaml test
```

5. Create the submission.csv ([config file example](docs/config_inference_example.yml))

```bash
python -m torchtmpl.main inference.yaml sub
```

6. Submit the submission.csv file:

```bash
kaggle competitions submit -c 3md4040-2025-challenge -f submission.csv -m "Message"
```

### Cluster experimentation

For running the code on a cluster, we provide an example script for starting an experimentation on a SLURM based cluster.
The script we provide is dedicated to a use on our clusters and you may need to adapt it to your setting. 
Then running the simulation can be as simple as :

1. Connect to the frontal with SSH [Guide](https://dce.pages.centralesupelec.fr/03_connection/#using-visual-studio-code) 

2. Commit your changes 

3. Submit the job:

```bash
python3 submit-slurm.py train_yaml.yaml
```

## Project Structure

### Tree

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



## Minimum Viable Product (MVP) milestones

- [x] **DATA** : write a PlanktonDataset as pytorch Dataset
- [x] **MODEL** : implement a basic baseline model,
- [x] **METRICS** : implement the basic metrics of interest, in particulier F1 score
- [x] **SUBMISSION** : Write the test function to generate the submission file
- [x] **LOG** : Consider logging your experiments to online dashboards (e.g. wandb)
- [x] **DCE** : Run your first experiments with basic models, basic pipelines, small set of training data, and make your first submissions

## Useful links

- [Regression Problem Example](https://frezza.pages.centralesupelec.fr/teachml2/Supports/NeuralNetworks/02-ffn.html#/example-on-a-regression-problem-1)
- [Evaluated criterion](https://frezza.pages.centralesupelec.fr/teachml2/Supports/NeuralNetworks/00-intro.html#/evaluation-33/0)


## Infrastructure

Training and hyperparameter sweeps were executed on the **Data Centre d’Enseignement (DCE)** GPU cluster at CentraleSupélec.

> *J. Fix, S. Vialle, R. Hellequin, C. Mercier, P. Mercier, J.-B. Tavernier (2022).  
> Feedback from a data center for education at CentraleSupélec engineering school.  
> EduPar-22: 12th NSF/TCPP Workshop on Parallel and Distributed Computing Education.*

The DCE is funded by the Eurométropole de Metz, Région Grand Est, CentraleSupélec & its foundation, and the Conseil Départemental de Moselle.
