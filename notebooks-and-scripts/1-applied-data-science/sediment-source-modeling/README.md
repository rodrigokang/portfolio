# Sediment Source Modeling

This directory contains the Python implementations accompanying **Sediment Source Modeling**, a project within the portfolio *Data Science Across Domains: From Methods and Models to Business Applications*.

The project investigates sediment source apportionment using geochemical and colour fingerprints to estimate the relative contributions of different sediment sources. The objective is to assess the accuracy and reliability of alternative mixing models and their potential to support environmental monitoring, erosion control and catchment management.

Four modelling approaches are implemented across three Python notebooks:

- **McCaffrey-style Mixing Model** — constrained least-squares estimation adapted from geochemical production allocation methods developed for the petroleum industry.
- **Sandoval-style Mixing Model** — constrained ratio-based deconvolution using tracer log-ratios and the centred log-ratio transformation.
- **Bootstrapped Mixing Model (BMM)** — probabilistic source apportionment through Monte Carlo simulation and repeated constrained optimisation.
- **Bayesian Mixing Model** — posterior inference using a Gaussian likelihood, a Dirichlet prior and importance sampling.

The implementations compare source proportion accuracy, dominant-source identification and uncertainty quantification, illustrating how quantitative methods developed for petroleum production allocation can be adapted to environmental management problems.

## Repository Structure

```text
sediment-source-modeling/
├── data/
├── output-mccaffrey/
│   ├── figures/
│   └── tables/
├── output-sandoval/
│   ├── figures/
│   └── tables/
├── output-batista/
│   ├── figures/
│   └── tables/
├── mccaffrey.ipynb
├── sandoval.ipynb
├── batista.ipynb
├── mccaffrey.html
├── sandoval.html
├── batista.html
├── requirements.txt
└── README.md
```

- `data/` — Input datasets required by the three implementations.
- `mccaffrey.ipynb` — Deterministic source apportionment using constrained least squares.
- `sandoval.ipynb` — Deterministic source apportionment using tracer log-ratios.
- `batista.ipynb` — Tracer discrimination, probabilistic mixing models and uncertainty evaluation.
- `output-*/` — Generated figures, tables and model evaluation results.
- `*.html` — Rendered notebooks for direct inspection without executing the Python code.
- `requirements.txt` — Python dependencies required to run the implementations.

## Dataset

The analysis is based on the experimental sediment fingerprinting dataset published by Batista, Laceby and Evrard (2022), collected from the Mano and Niida river catchments in Fukushima Prefecture, Japan.

The dataset contains:

- 70 source samples representing cropland, forest, subsurface material and decontaminated soils.
- 79 laboratory mixtures with known source proportions.
- Nine selected tracers comprising five geochemical and four colour parameters.

An additional set of 79 virtual mixtures is generated within the probabilistic implementation using the estimated source distributions and known laboratory mixture proportions.

The original publication and its supplementary material are available at:

Batista, P. V. G., Laceby, J. P., and Evrard, O. (2022). [How to evaluate sediment fingerprinting source apportionments](https://doi.org/10.1007/s11368-022-03157-4). *Journal of Soils and Sediments*, 22, 1315–1328.

The original input datasets are not distributed with this implementation. To reproduce the analysis, obtain the supplementary material associated with the publication and prepare the required input files in the local `data/` directory.

## Reproducing the Analysis

Install the required Python dependencies:

```bash
pip install -r requirements.txt
```

Open the corresponding Jupyter notebook and execute its cells sequentially.

Each notebook operates independently and exports its figures and evaluation tables to the corresponding output directory.

Random seeds are defined in the stochastic implementations to support computational reproducibility.

## Portfolio Project

The problem definition, mathematical formulations, methodology, comparative results, environmental management implications and limitations are presented in the corresponding portfolio project.

[Data Science Across Domains – Portfolio Website](https://rodrigokang.github.io/portfolio)

## Copyright

Copyright © Rodrigo Kang.

All rights reserved.