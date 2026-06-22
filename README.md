# scRUEDA

**Reconstruction of Unmapped Expression via Denoising Adaptation** — a cross-species single-cell RNA-seq integration and translation framework.

scRUEDA builds latent-space models that integrate and translate cell representations across species (*Homo sapiens* and *Mus musculus*), using lung and pancreas scRNA-seq data from [CELLxGENE Census](https://cellxgene.cziscience.com/). It follows a SATURN-style approach, leveraging ESM protein embeddings derived from Ensembl peptide sequences to align genes across species.

## Repository structure

```
scRUEDA/
├── src/rueda/            # Core package
│   ├── rueda.py          # Main model implementation
│   ├── metrics.py        # Evaluation metrics
│   ├── dataloader.py     # Data loading utilities
│   └── plots.py          # Plotting helpers
├── docs/
│   ├── notebooks/        # Analysis pipeline (see below)
│   ├── figures/          # Generated figures
│   ├── scripts/          # Supporting scripts
│   └── legacy_notebooks/ # Archived earlier experiments
├── data/                 # Datasets (not tracked — see Data)
├── pyproject.toml
└── setup.py
```

## Analysis pipeline

The workflow lives in `docs/notebooks/`, organized in stages:

- **`00_dataset/`** — dataset assembly and gene-to-ESM embedding generation
- **`01_integration/`** — cross-species integration (ABACO, DGD, SATURN)
- **`02_translation/`** — cross-species translation (conditional flow matching, CGD/CFGD)
- **`03_masking/`** — masking and density-evolution experiments
- **`04_evaluation/`** — evaluation of reconstructed expression

## Installation

Requires Python ≥ 3.10. Install the package in editable mode:

```bash
pip install -e .
```

The analyses use a conda environment (`rueda`) with: `scanpy`, `anndata`, `umap-learn`, `seaborn`, `scipy`, `statsmodels`, and `requests`.

## Data

Datasets are **not tracked in this repository** (see `.gitignore`). The `data/` directory is expected to contain filtered and processed AnnData (`.h5ad`) files of human and mouse lung/pancreas scRNA-seq counts from CELLxGENE Census, plus Ensembl peptide FASTA files used to compute ESM protein embeddings. Expression is stored as raw integer counts in `X`, with Ensembl gene IDs in `var['feature_id']` and gene symbols in `var['feature_name']`.

## License

This project is part of an MSc thesis. Contact the author regarding reuse.
