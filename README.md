# SNOWFL: Contribution-guided Model Scaling in Federated Learning via SNIP Pruning and Owen Values

Code for the paper by Hossein KhademSohi, Ali Mollaahmadi Dehaghi, Mohammad Moshirpour, Jiayu Zhou, Hadi Hemmati, and Steve Drew.

This repository holds the implementation of SNOWFL and of the seven baselines in one codebase, the configuration and runner scripts of all reported runs, the script that generates the tables of the paper from the run outputs, and the scripts that measure the cost of a client step and of a server round.

<p align="center">
  <img src="figures/snowfl_overview.png" alt="SNOWFL overview" width="92%"/>
</p>

## Overview

In cross-device federated learning the devices differ in compute by orders of magnitude, so each device trains a submodel sized to its hardware. Width scaling and early exits make this possible, but the server then receives updates that differ in quality as well as in size, and standard aggregation weights them by sample count alone.

SNOWFL measures the contribution of each device with a structure that heterogeneous training already has. Devices that train the same submodel form a tier, and the tiers act as coalitions.

- **Phase I, tier construction.** The server prunes the global model with [SNIP](https://arxiv.org/abs/1810.02340) on a small public set into nested subnetworks, one per tier, with fixed exit depths. Each tier ranks its channels on the loss of its own exit. All tiers then share one coordinate system, so their updates can be compared and aggregated directly.
- **Phase II, valuation and reassignment.** In each round a quotient game over the tiers gives each tier its Shapley value, estimated from sampled orderings. Within a tier the credit is split by how well a client's update aligns with the aggregate direction and by what it adds beyond its peers. The smoothed scores decide which tier each client occupies at the periodic reassignment, under fixed tier capacities.

Clients are sampled uniformly, as in the baselines, and aggregation stays size-weighted averaging. A two-client floor makes sure that each tier trains at least two of the sampled clients in a round. The valuation uses only the transmitted updates and adds 1 to 2 seconds of server time per round in our runs.

## Results

Validation-selected average exit accuracy (%), mean over seeds 15, 16, and 17. Checkpoints and hyperparameters are selected on validation data, and the test set is used only to report numbers.

| Method | CIFAR-10 (a=0.1) | CIFAR-10 (a=0.5) | CIFAR-100 (a=0.1) | CIFAR-100 (a=0.5) | FEMNIST | Shakespeare | Tiny-ImageNet (a=0.1) | Tiny-ImageNet (a=0.5) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| HeteroFL | 37.40 | 72.54 | 21.48 | 32.89 | 83.90 | 50.33 | 25.41 | 30.99 |
| FjORD | 32.38 | 71.27 | 18.61 | 29.53 | 80.33 | 50.32 | 25.44 | 31.08 |
| DepthFL | 48.63 | 67.09 | 24.74 | 32.18 | 82.27 | 56.46 | 36.05 | 41.73 |
| InclusiveFL | 28.05 | 57.68 | 17.29 | 26.51 | 82.08 | 52.56 | 33.80 | 39.32 |
| ReeFL | 49.15 | 60.47 | 22.86 | 28.35 | 61.65 | 55.96 | 40.51 | 44.86 |
| ScaleFL | 51.05 | 72.71 | 26.12 | 36.02 | 81.33 | 52.47 | 39.90 | 45.33 |
| DarkDistill | 34.06 | 55.51 | 17.92 | 22.87 | 71.07 | 42.80 | 32.39 | 37.83 |
| Lite-SNOWFL | **59.28** | 75.60 | 29.85 | 39.39 | **85.33** | **56.55** | 45.00 | 49.88 |
| SNOWFL | **59.28** | **76.63** | **30.34** | **40.87** | **85.33** | **56.55** | **46.31** | **51.22** |

SNOWFL is above all seven baselines in all eight settings. Lite-SNOWFL is one fixed schedule (reassignment every 20 rounds, gamma 0.99) with no selection, and it is best or second best in all eight. On FEMNIST and Shakespeare the tiers are fixed, so the two rows are the same runs.

<p align="center">
  <img src="figures/convergence_cifar.png" alt="Average exit accuracy over the rounds on CIFAR-10 and CIFAR-100" width="96%"/>
</p>

## Installation

The code runs on Python 3.8 with PyTorch, Flower 0.17 and Ray 1.13.

```bash
pip install -r requirements.txt
```

The reported runs used two environments, PyTorch 1.12.0 with CUDA 11.3 and PyTorch 2.1.2 with CUDA 12.1. Their Apptainer definitions are in `containers/`, and `requirements.txt` lists the packages of the second one. Both definitions set `max_calls=1` on the Ray client task of Flower, so that each client runs in a fresh worker process. Early-exit accuracies are mildly sensitive to the CUDA and cuDNN numerics, so use a matching environment for an exact reproduction. The runs on the PyTorch 2.1.2 image were launched with `NVIDIA_TF32_OVERRIDE=0` and `APPTAINERENV_NVIDIA_TF32_OVERRIDE=0`.

## Data

CIFAR-10, CIFAR-100 and Tiny-ImageNet are downloaded into `./datasets` on first use. FEMNIST and Shakespeare use the LEAF partitions by writer and by speaker. Their loaders read the LEAF files from `./datasets/ReeFL` and otherwise fetch the `flwrlabs/femnist` and `flwrlabs/shakespeare` copies with the Hugging Face `datasets` package. The Tiny-ImageNet runs start from the public ImageNet-pretrained DeiT-Small of `timm`.

For CIFAR and Tiny-ImageNet the 100 clients are drawn once per setting by Dirichlet sampling, and 5% of the training data is held out as the public set of the server before the clients are partitioned.

## Quick start

Two rounds of SNOWFL on CIFAR-10 on the current machine:

```bash
SNOWFL_VENV=1 python cluster/submit.py --run snowfl_T20_g0.5 --setting cifar10_a0.5 --seed 15 --local --set SNOWFL_NUM_ROUNDS=2
```

`SNOWFL_VENV=1` runs with `python3.8` from the environment in `./venv`. Without it the run uses the container image that `SNOWFL_SIF` points to. The result file goes to `results_snowfl/cifar10_a0.5/`.

A run is `main.py` with a YAML file and overrides in dot notation. The YAML files at the top level hold the model and data settings of each benchmark, `configs/` holds method-specific settings of the baselines, and the runner scripts in `cluster/` put together the overrides of each method.

## Reproducing the reported runs

`cluster/reported_runs.json` lists all reported runs. Each entry gives the run name, the setting, the runner script, the environment variables that configure the runner, and the result file it writes. All runs use seeds 15, 16, and 17.

```bash
python cluster/submit.py --list
python cluster/submit.py --run snowfl_T20_g0.5 --setting cifar10_a0.1 --dry-run
python cluster/submit.py --run snowfl_T20_g0.5 --setting cifar10_a0.1 -- --time=12:00:00 --gres=gpu:1
python cluster/submit.py --run heterofl --setting femnist --seed 15 --local
```

Without `--local` the launcher submits one Slurm job per seed and passes the arguments after `--` to `sbatch`. With `--local` it runs the same script with `bash` on the current machine. The runner scripts are in `cluster/`:

| Script | Runs |
|---|---|
| `snowfl_cifar.sbatch` | SNOWFL on CIFAR-10 and CIFAR-100, including ablations, sensitivity and device mixes |
| `baseline_cifar.sbatch` | the seven baselines on CIFAR-10 and CIFAR-100 |
| `snowfl_leaf.sbatch` | SNOWFL on FEMNIST and Shakespeare |
| `baseline_femnist.sbatch`, `baseline_shakespeare.sbatch` | the baselines on FEMNIST and Shakespeare |
| `tiny_imagenet.sbatch` | all methods on Tiny-ImageNet with DeiT-Small |

The scripts are run from the repository root. `snowfl_cifar.sbatch` and `tiny_imagenet.sbatch` run in the Apptainer image that `SNOWFL_SIF` points to. The other scripts do so when `SNOWFL_CONTAINER=1` is set and use the virtual environment in `./venv` otherwise, and `snowfl_cifar.sbatch` uses `./venv` with `SNOWFL_VENV=1`. Checkpoints go to `./snowfl_runs` and `./vit_runs`, or under `$SNOWFL_SCRATCH` when that variable is set, and a job that is submitted again resumes its run from the last saved round.

Result files are written to `results_snowfl/` and `results_vit/`. When the runs are finished, the tables of the paper are printed by

```bash
python analysis/make_tables.py
```

This gives the validation-selected and final-round tables, the paired differences with their 95% intervals, the per-exit accuracies, the mechanism-isolation tables, the sensitivity tables, the two hyperparameter-selection tables and the device-mix table. Cells whose runs are not there yet show `--`.

## Cost measurements

```bash
python benchmarks/client_cost.py
python benchmarks/server_cost.py
```

The first script measures the step time, the peak memory and the energy of one local round for each tier of ResNet-110, for SNOWFL and for ScaleFL. The second measures the time and energy of one server round with the valuation. Energy is read from the RAPL counter of the processor.

## Repository structure

```
main.py, config.py        entry point and configuration loader
*.yaml, configs/          benchmark and method configurations
src/data/                 datasets and client partitioning
src/models/               backbones with early exits, SNIP pruning
src/apps/                 client and server applications of each method
src/server/strategies/    aggregation strategies of SNOWFL and the baselines
src/server/strategies/valuations/   Owen-style valuation
cluster/                  runner scripts, list of reported runs, launcher
analysis/                 table generation from the result files
benchmarks/               client and server cost measurements
containers/               definitions of the two software environments
```

## Citation

```bibtex
@misc{khademsohi2026snowfl,
  title   = {SNOWFL: Contribution-guided Model Scaling in Federated Learning via SNIP Pruning and Owen Values},
  author  = {KhademSohi, Hossein and Mollaahmadi Dehaghi, Ali and Moshirpour, Mohammad and Zhou, Jiayu and Hemmati, Hadi and Drew, Steve},
  year    = {2026}
}
```

## Acknowledgment

This repository builds on the public ReeFL codebase of Lee et al. (ICML 2024), which provides the simulation framework and several of the baseline implementations.

## License

MIT, see `LICENSE`.
