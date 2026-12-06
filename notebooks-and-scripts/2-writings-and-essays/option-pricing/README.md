# Option Pricing with Path Integrals

This directory contains the computational implementation accompanying the essay **Option Pricing with Path Integrals**, part of the portfolio *Data Science Across Domains*.

The implementation examines the numerical pricing of European call options using standard Monte Carlo and Metropolis–Hastings methods, with the analytical Black–Scholes solution as a reference.

## Directory Structure

```text
option-pricing/
├── option-pricing.ipynb
├── README.md
├── requirements.txt
└── output/
    ├── figures/
    └── tables/
```

The `output` directory is created automatically when the notebook is executed. Figures are saved in PNG format and tables in CSV format.

## Environment Setup

The implementation uses Python 3.12.

Create and activate a Conda environment:

```bash
conda create -n option-pricing python=3.12
conda activate option-pricing
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name option-pricing --display-name "Python (Option Pricing)"
```

## Execution

Open `option-pricing.ipynb` using Jupyter or Visual Studio Code, select the **Python (Option Pricing)** kernel, and execute all cells sequentially from the notebook directory.

An internet connection is required to retrieve historical market data from Yahoo Finance.

## Reproducibility

A fixed random seed and a fixed historical observation period are used to support reproducibility. Numerical results may vary across library versions or following revisions to the historical market data.

## Author

Rodrigo Kang