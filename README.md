# SIMSHIFT: A Benchmark for Adapting Neural Surrogates to Distribution Shifts

<div align="center">

![Figure 1](./res/figure_1.png)

</div>

## Overview

This repository contains the datasets, dataloaders, baseline models, unsupervised domain adatpation algorithms and model selection strategies together with experiments and evaluation protocols for **SIMSHIFT**, a benchmark designed to evaluate Unsupervised Domain Adaptation (UDA) methods for neural surrogates of physical simulations. The benchmark's datasets target real world industrial scenarios and provides distribution shifts across parameter configurations in mesh-based PDE simulations.

**Datasets:**

- **Hot rolling**
- **Sheet metal forming**
- **Electric motor design**
- **Heatsink desing**

All the datasets are hosted on Huggingface at [https://huggingface.co/datasets/simshift/SIMSHIFT_data](https://huggingface.co/datasets/simshift/SIMSHIFT_data).

### 1. Installation

Create a new virual environment (the code was developed and tested with python 3.11):

```bash
conda create -n simshift python=3.11
conda activate simshift
```

First please install you desired torch version (the repo was tested with torch 2.6.0), as shown [here](https://pytorch.org/get-started/locally/). If you are on a linux system and have cuda 12.6, the command would be:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
```

Additionally, we use [PyTorch Geometric (PyG)](https://pytorch-geometric.readthedocs.io/), please install it as follows:

```bash
pip install torch_geometric
```

We also need `torch-scatter`. To install it, first check your PyTorch and CUDA version:

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')"
```

Then install the packages above as described in the respective [documentations](https://pypi.org/project/torch-scatter/). For torch 2.6.0 and CUDA 12.6, it would work like:

```bash
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu126.html
```

Then install torch-cluster with:
```bash
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu126.html
```

Finally, install the `simshift` package, via:

```
pip install -e .
```

#### 3. Custom domain splits

A utility for splitting simulation datasets into source/target domains with train/val/test splits for domain adaptation experiments.

##### Overview

The domain splitter creates dataset splits based on a conditioning parameter, enabling controlled domain adaptation experiments with varying difficulty levels (easy, medium, hard). It ensures:

- **Source domain**: Fixed parameter range with train/val/test splits
- **Target domains**: Different parameter ranges per difficulty with train/test splits
- **No overlap**: Uses half-open intervals `[min, max)` to prevent samples appearing in multiple domains

##### Usage

```bash
python domain_splitter.py \
    --data-path /path/to/dataset \
    --config-file configs/motor.json \
    --output-name splits.json
```

##### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--data-path` | Yes | Path to the dataset directory (must contain `metadata.csv`) |
| `--config-file` | Yes | JSON configuration file defining domain ranges and split ratios |
| `--output-name` | No | Output filename (default: `splits.json`) |

##### Configuration File

Create a JSON config file specifying the splitting parameters:

```json
{
    "seed": 42,
    "source_ratios": [0.6, 0.2, 0.2],
    "target_ratios": [0.6, 0.4],
    "split_column": "Geometry.Rotor.dr3",
    "source_range": [0, 119],
    "target_ranges": {
        "easy": [119, 121],
        "medium": [121, 123],
        "hard": [123, 126]
    }
}
```

##### Config Parameters

| Parameter | Description |
|-----------|-------------|
| `seed` | Random seed for reproducibility |
| `source_ratios` | `[train, val, test]` ratios for source domain (must sum to 1.0) |
| `target_ratios` | `[train, test]` ratios for target domain (must sum to 1.0) |
| `split_column` | Column name in `metadata.csv` to use for domain splitting |
| `source_range` | `[min, max)` range for source domain samples |
| `target_ranges` | Dict mapping difficulty names to `[min, max)` ranges |

##### Output Format

The output `splits.json` has the following structure:

```json
{
    "easy": {
        "src": {
            "train": ["sample_001", "sample_002", ...],
            "val": ["sample_010", ...],
            "test": ["sample_020", ...]
        },
        "tgt": {
            "train": ["sample_100", ...],
            "val": [],
            "test": ["sample_150", ...]
        }
    },
    "medium": { ... },
    "hard": { ... }
}
```

##### Requirements

- The dataset directory must contain a `metadata.csv` file with:
  - A `sample_id` column identifying each sample
  - The conditioning column specified in `split_column`

##### Example

We provide all predefined splitting configs of the paper [here](./split_configs/)

```bash
# Split the motor dataset
python domain_splitter.py \
    --data-path ./data/motor \
    --config-file ./split_configs/motor.json

# Example output:
# Difficulty: easy
#   Source - Train: 120, Val: 40, Test: 40
#   Target - Train: 30, Test: 20
# Difficulty: medium
#   Source - Train: 120, Val: 40, Test: 40
#   Target - Train: 24, Test: 16
# ...
```

