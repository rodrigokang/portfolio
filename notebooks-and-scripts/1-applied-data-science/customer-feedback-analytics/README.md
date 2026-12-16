# Customer Feedback Analytics

## Local Development Environment

The project uses Python, PySpark, and Delta Lake for large-scale customer feedback processing.

Local development is carried out in a Linux environment. On Windows, WSL2 with Ubuntu provides the execution environment, while Visual Studio Code provides the development interface.

### Requirements

- Linux or Windows with WSL2 and Ubuntu
- Conda (Miniforge recommended)
- Visual Studio Code with Python and Jupyter extensions

### Environment Setup

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate customer-feedback
```

### Data Storage

Store the datasets in the native Linux file system:

```bash
mkdir -p ~/customer-feedback-data/{raw,interim,processed}
```

Place the original datasets in the `raw/` directory. Dataset sources and descriptions are provided in [DATASET.md](DATASET.md).

Configure the data directory:

```bash
conda env config vars set CUSTOMER_FEEDBACK_DATA_DIR="$HOME/customer-feedback-data"

conda deactivate
conda activate customer-feedback
```

The data directory is kept separate from the version-controlled source code. This avoids committing large datasets and ensures compatibility with Linux file permissions required by Hadoop and Delta Lake.

Install the local Python package in editable mode from the project root:

```bash
python -m pip install -e .
```

### Environment Validation

Run the following scripts from the project root:

```bash
python scripts/check_spark.py
python scripts/check_delta.py
```

These scripts validate Spark execution and Delta Lake read/write operations.

For notebook-based development, select the `customer-feedback` Python environment as the Jupyter kernel.