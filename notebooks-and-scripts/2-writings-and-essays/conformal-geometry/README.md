# Conformal Geometry and Electrostatics in Three Dimensions

This directory contains the computational implementations accompanying the essay **Conformal Geometry and Electrostatics in Three Dimensions**, part of the portfolio *Data Science Across Domains*.

The implementations examine the numerical solution of electrostatic boundary-value problems using conformal transformations, finite difference methods, sparse linear systems and the reconstruction of electrostatic potentials and electric fields in the original geometries.

## Directory Structure

```text
conformal-geometry/
├── sphere-tangent-to-a-conducting-plane.ipynb
├── intersecting-spheres.ipynb
├── README.md
├── requirements.txt
├── output-sphere-conducting-plane/
│   ├── figures/
│   └── results/
└── outputs-intersecting-spheres/
    ├── figures/
    └── tables/
```

The output directories are created automatically when the notebooks are executed. Figures are saved in PNG format and numerical results in CSV format.

## Environment Setup

The environment is configured to use Python 3.13.

Create and activate a Conda environment:

```bash
conda create -n conformal-geometry python=3.13
conda activate conformal-geometry
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name conformal-geometry --display-name "Python (Conformal Geometry)"
```

## Execution

Open the notebooks using Jupyter or Visual Studio Code, select the **Python (Conformal Geometry)** kernel, and execute all cells sequentially from the notebook directory.

The notebooks can be executed independently. No external datasets are required.

## Reproducibility

The computational domains, grid resolutions, boundary conditions and numerical methods are defined explicitly within each notebook. Numerical results may vary slightly across library versions and computing platforms. Execution times depend on the hardware and software environment.

## Author

Rodrigo Kang