# Portfolio Construction and Risk Diversification

This directory contains the Python implementation of **Portfolio Construction and Risk Diversification**, part of the portfolio *Data Science Across Domains: From Methods and Models to Business Applications*.

The project examines how dependencies between financial assets can inform capital allocation and risk diversification. Principal Component Analysis (PCA) and hierarchical clustering are used to examine the risk structure of asset returns. A portfolio constructed using Hierarchical Risk Parity (HRP) is evaluated against an equally weighted benchmark through an out-of-sample backtest with monthly rebalancing and a rolling estimation window of 252 trading days.

## Directory Structure

```text
portfolio-construction/
├── requirements.txt
├── README.md
├── portfolio-construction.ipynb
├── portfolio-construction.html
└── output/
    ├── figures/
    └── tables/
```

- `requirements.txt` — Python dependencies.
- `portfolio-construction.ipynb` — Complete implementation and analysis.
- `portfolio-construction.html` — HTML version of the notebook.
- `output/figures/` — Figures in PNG format.
- `output/tables/` — Results tables in CSV format.

## Environment Setup

The implementation uses Python 3.13. With Conda installed, run the following commands from this directory:

```powershell
conda create -n portfolio-construction python=3.13
conda activate portfolio-construction
python -m pip install -r requirements.txt
python -m ipykernel install --user --name portfolio-construction --display-name "Python (Portfolio Construction)"
```

Verify the installed dependencies:

```powershell
python -m pip check
```

## Running the Notebook

Open `portfolio-construction.ipynb` in JupyterLab, select the **Python (Portfolio Construction)** kernel, and run all cells in order from a fresh kernel. JupyterLab is assumed to be installed separately.

Historical adjusted prices are retrieved from Yahoo Finance through `yfinance`. An internet connection is required. The notebook creates the output directories automatically and exports the figures and tables used in the project. Results may vary if the data provider revises historical prices or package versions change.

## HTML Export

To regenerate the HTML version of the executed notebook, run the following command from this directory with the project environment active:

```powershell
python -m nbconvert --to html portfolio-construction.ipynb
```

## Copyright

Copyright © Rodrigo Kang.

All rights reserved.