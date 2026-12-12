# Credit Card Fraud Detection

This directory contains the Python implementation accompanying **Credit Card Fraud Detection**, a project in the portfolio *Data Science Across Domains: From Methods and Models to Business Applications*.

The project compares supervised classification models under severe class imbalance, evaluating the effect of random undersampling and SMOTE against training on the original class distribution. Particular emphasis is placed on model selection, fraud detection performance and the operational trade-off between detected fraud and false alarms.

## Directory Structure

```text
fraud-detection/
├── data/
│   └── creditcard.csv.zip
├── output/
│   ├── figures/
│   └── tables/
├── requirements.txt
├── README.md
├── fraud-detection.ipynb
└── fraud-detection.html
```

- `data/` — Local dataset (not included in the repository).
- `output/figures/` — Figures generated during the analysis (`.png`).
- `output/tables/` — Tables generated during the analysis (`.csv`).
- `requirements.txt` — Python dependencies.
- `fraud-detection.ipynb` — Complete implementation.
- `fraud-detection.html` — HTML version of the executed notebook.

## Dataset

The analysis is based on the publicly available **Credit Card Fraud Detection** dataset provided by the Machine Learning Group of Université Libre de Bruxelles (ULB) and hosted on [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

The dataset is not included in the repository due to its size. Download it from the original source and place it in the local `data/` directory as `creditcard.csv.zip`. The notebook reads the compressed file directly, so extraction is not required.

## Environment Setup

Run the following commands from the `fraud-detection/` directory with Conda installed:

```bash
conda create -n fraud-detection python=3.13
conda activate fraud-detection
python -m pip install -r requirements.txt
python -m ipykernel install --user --name fraud-detection --display-name "Python (Fraud Detection)"
```

To check the installed dependencies:

```bash
python -m pip check
```

## Running the Notebook

Open `fraud-detection.ipynb` in Jupyter or Visual Studio Code, select the **Python (Fraud Detection)** kernel and run all cells in order.

The notebook automatically creates the output directories and saves the generated figures and tables.

To export the executed notebook to HTML, run:

```bash
jupyter nbconvert --to html fraud-detection.ipynb
```

## Portfolio Project

The methodology, results and discussion are presented in the corresponding project in [Data Science Across Domains](https://rodrigokang.github.io/portfolio).

## Copyright

Copyright © Rodrigo Kang.

All rights reserved.

