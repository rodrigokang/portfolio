# Equity Risk Assessment

This project applies statistical factor models to assess the systematic risk exposures of an equity investment. Using Apple Inc. (AAPL) as a case study, the analysis compares the Capital Asset Pricing Model (CAPM) and the Fama–French three-factor model to examine historical risk exposures, factor contributions to return variance and their implications for investment and portfolio management decisions.

## Project Structure

```text
equity-risk-assessment/
├── capm-model.ipynb
├── capm-model.html
├── fama-french-model.ipynb
├── fama-french-model.html
├── output/
│   ├── figures/
│   └── tables/
├── requirements.txt
└── README.md
```

## Implementations

The analysis is organised into two independent Python notebooks:

| Notebook | Description |
|:---:|:---:|
| [CAPM](capm-model.ipynb) | Market risk exposure, residual diagnostics, robust statistical inference and variance decomposition. |
| [Fama–French](fama-french-model.ipynb) | Multifactor risk exposure, factor risk attribution, model comparison and portfolio implications. |

Both notebooks include data acquisition, preprocessing, exploratory analysis, model estimation and interpretation of results.

## Data Sources

- [Yahoo Finance](https://finance.yahoo.com/): daily adjusted closing prices for Apple Inc.
- [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): daily market, size and value factor returns and risk-free rates.

The analysis covers the period from January 2020 to December 2024, comprising 1,258 daily observations.

Data are retrieved directly from their respective sources during notebook execution.

## Environment Setup

The implementations were developed using Python 3.12.

Create and activate a dedicated Conda environment:

```bash
conda create -n equity-risk-assessment python=3.12
conda activate equity-risk-assessment
```

Install the required dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name equity-risk-assessment --display-name "Python (Equity Risk Assessment)"
```

## Execution

Open either notebook in a Jupyter-compatible environment, select the `Python (Equity Risk Assessment)` kernel and execute all cells sequentially.

The notebooks are independent and can be executed in any order. An internet connection is required to retrieve the historical financial data.

## Outputs

The generated results are stored in the `output/` directory:

| Directory | Contents | Format |
|:---:|:---:|:---:|
| `output/figures/` | Statistical visualisations and risk analysis figures | PNG (300 DPI) |
| `output/tables/` | Model estimates, diagnostic tests, evaluation metrics and risk scenarios | CSV |

The output directories are created automatically during notebook execution. Existing output files are overwritten when the corresponding cells are executed again.

Historical data may be revised by the original providers, and minor numerical differences may occur when reproducing the analysis.

## Portfolio

The financial context, methodology, empirical findings and investment implications are presented in [Data Science Across Domains](https://rodrigokang.github.io/portfolio).