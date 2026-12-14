# Customer Value and Retention

Part of *Data Science Across Domains*.

This project combines customer segmentation, churn prediction and economic valuation to support customer management and retention planning in a non-contractual retail setting. Using transactional data from the AdventureWorks sample database, it develops an analytical workflow from SQL data extraction and statistical modelling to the persistence of customer-level results in PostgreSQL and their presentation through an interactive dashboard.

The objective is to identify differences in purchasing behaviour, estimate the risk of customer inactivity and assess economic contribution. The results support commercial prioritisation rather than establish the effectiveness of retention interventions.

## Analytical Components

| Analysis | Approach | Purpose |
|:---:|:---:|:---:|
| [Customer Segmentation](rfm.ipynb) | RFM analysis, K-Means and variance-weighted scoring | Identify behavioural segments and prioritise customers within each segment. |
| [Churn Prediction](churn.ipynb) | Supervised classification, probability calibration and ranking evaluation | Estimate the probability of purchasing inactivity over the following year. |
| [Customer Lifetime Value Estimation](clv.ipynb) | Historical profitability, estimated retention probabilities and segment-specific discount rates | Assess economic value under explicit valuation assumptions. |

The descriptive RFM analysis covers 19,119 customers as at 30 June 2025. The churn and CLV analyses use a separate historical cohort of 6,206 customers as at 30 June 2024, with churn outcomes observed over the following year. These populations are not combined into a single customer ranking.

The analysis identifies nine behavioural segments. The calibrated XGBoost churn model achieves a held-out ROC AUC of 0.8641 and an Average Precision of 0.6966. Reviewing the 10% of test customers with the highest estimated risk captures 46.98% of observed churners.

The economic analysis also identifies high-spending segments with negative estimated gross product profitability, illustrating why expenditure alone is not sufficient to assess customer value.

CLV is a conditional economic valuation, not a validated forecast of realised future profit. The accompanying regression experiment evaluates whether supervised learning can approximate this valuation; its predictions are not used as the primary economic indicator in the dashboard. Churn performance is assessed within a historical cohort rather than through independent out-of-time validation.

## Project Structure

```text
customer-value-and-retention/
├── README.md
├── requirements.txt
├── local_config.py
├── rfm.ipynb
├── rfm.html
├── churn.ipynb
├── churn.html
├── clv.ipynb
├── clv.html
├── data/
│   ├── adventure-works-db/
│   └── customer-analytics-erd.png
├── sql/
│   ├── create_customer_segmentation.sql
│   ├── create_customer_churn_prediction.sql
│   └── create_customer_clv_prediction.sql
├── outputs-rfm/
│   ├── figures/
│   └── tables/
├── outputs-churn/
│   ├── figures/
│   └── tables/
├── outputs-clv/
│   ├── figures/
│   └── tables/
└── dashboard/
    ├── README.md
    ├── app.py
    ├── auth_helpers.py
    ├── export_snapshots.py
    ├── assets/
    ├── data/
    ├── ui/
    └── utils/
```

The notebooks contain the complete analytical implementations, and their HTML exports provide a readable record of the executed analyses. The output directories contain the figures and summary tables used in the portfolio write-up.

The SQL scripts define the persistent analytical tables and are executed by the corresponding notebooks.

The `local_config.py` file contains local database credentials and is not included in the repository.

## Analytical Workflow

```mermaid
flowchart TD
    A[AdventureWorks - PostgreSQL] --> R[rfm.ipynb]
    A --> C[churn.ipynb]
    A --> L[clv.ipynb]

    subgraph PG[PostgreSQL - analytics schema]
        RS[customer_segmentation]
        CS[customer_churn_prediction]
        LS[customer_clv_prediction]
    end

    R --> RS
    C --> CS
    CS --> L
    L --> LS

    RS --> E[export_snapshots.py]
    CS --> E
    LS --> E

    E --> D[Validated CSV snapshots]
    D --> S[Streamlit dashboard]
```

PostgreSQL is the authoritative store of analytical results. The export script provides a portable representation of the persisted snapshots, allowing the dashboard to operate independently of the database.

The application neither trains models nor modifies the analytical tables.

## Environment Setup

The project was developed using Python 3.13. A dedicated Conda environment is recommended to isolate project dependencies.

All commands are intended to be run from the root of this implementation directory unless otherwise indicated.

### Create and Activate the Environment

```bash
conda create -n customer-value-and-retention python=3.13
conda activate customer-value-and-retention
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The `requirements.txt` file contains all dependencies required for data processing, machine learning, visualisation, PostgreSQL connectivity, Jupyter notebooks, HTML exports and the interactive dashboard.

### Register the Jupyter Kernel

```bash
python -m ipykernel install --user --name customer-value-and-retention --display-name "Python (Customer Value and Retention)"
```

Select the `Python (Customer Value and Retention)` kernel when opening the notebooks in JupyterLab or Visual Studio Code.

### Activate an Existing Environment

Once the environment has been configured, only the following command is required before running the notebooks or the dashboard:

```bash
conda activate customer-value-and-retention
```

## Explore the Results

The notebooks can be reviewed directly in the repository or through their HTML exports in the portfolio.

With the Python environment activated, launch the interactive dashboard from the root of the implementation directory:

```bash
streamlit run dashboard/app.py
```

Open the dashboard on localhost and sign in using the demonstration credentials:

| Field | Value |
|:---:|:---:|
| Username | `demo` |
| Password | `portfolio` |

The CSV snapshots included in `dashboard/data/` are sufficient to run the dashboard. No PostgreSQL installation, database restoration, notebook execution or snapshot export is required for this purpose.

For details of the application, its indicators, limitations and module structure, see the [dashboard documentation](dashboard/README.md).

## Reproduce the Analytical Workflow

The following steps are required only when reproducing or modifying the analytical implementations. The Python environment must be configured and activated before proceeding.

### 1. Database Preparation

Install PostgreSQL and prepare an AdventureWorks database named `adventureworks`.

The supplied PostgreSQL installation script and accompanying CSV files are located in `data/adventure-works-db/`. The installation script uses relative paths when importing CSV files, so it must be executed from that directory.

For a fresh local database, with a PostgreSQL role authorised to create the database and install the required extensions, run:

```bash
psql -U postgres -d postgres -c "CREATE DATABASE adventureworks;"
cd data/adventure-works-db
psql -U postgres -d adventureworks -v ON_ERROR_STOP=1 -f install.sql
cd ../..
```

If the database has already been installed, skip these commands.

Use the supplied version of the data to reproduce the documented historical snapshots. The [entity-relationship diagram](data/customer-analytics-erd.png) provides a reference for the tables used in the analytical queries.

Create a local file named `local_config.py` in the root of the implementation directory:

```python
DB_USER = "your_database_user"
DB_PASSWORD = "your_database_password"
```

The notebooks connect to PostgreSQL using the following configuration:

| Parameter | Value |
|:---:|:---:|
| Host | `localhost` |
| Port | `5432` |
| Database | `adventureworks` |
| Analytical schema | `analytics` |

The configured role must be able to read the transactional tables and create and write the analytical tables in the `analytics` schema.

Keep `local_config.py` out of version control.

### 2. Execute the Notebooks

Launch JupyterLab from the implementation directory:

```bash
jupyter lab
```

Run the notebooks in the following order using the configured Python environment:

1. `rfm.ipynb`
2. `churn.ipynb`
3. `clv.ipynb`

The CLV analysis depends on the persisted churn probabilities and segment assignments. If the churn analysis is updated, regenerate the CLV results before exporting the analytical snapshots.

Each notebook generates its corresponding figures and summary tables and persists customer-level results in PostgreSQL.

| PostgreSQL Table | Reference Date | Customers |
|:---:|:---:|:---:|
| `analytics.customer_segmentation` | 2025-06-30 | 19,119 |
| `analytics.customer_churn_prediction` | 2024-06-30 | 6,206 |
| `analytics.customer_clv_prediction` | 2024-06-30 | 6,206 |

The corresponding figures and summary tables are stored in:

| Analysis | Output Directory |
|:---:|:---:|
| Customer Segmentation | `outputs-rfm/` |
| Churn Prediction | `outputs-churn/` |
| Customer Lifetime Value | `outputs-clv/` |

### 3. Export Analytical Snapshots

After the notebooks have completed, run:

```bash
python dashboard/export_snapshots.py
```

The script retrieves the persisted results from PostgreSQL within a read-only transaction, checks data integrity and consistency, and writes the following files to `dashboard/data/`:

```text
customer-segmentation.csv
customer-churn-prediction.csv
customer-clv-prediction.csv
```

These files constitute the analytical snapshots consumed by the dashboard.

When regenerating results, retain all three validated exports together to ensure consistency across the application.

The dashboard can subsequently be launched using:

```bash
streamlit run dashboard/app.py
```

If the application is already running, use the **Refresh data** button to reload the updated snapshots.

### 4. Regenerate the Notebook HTML Exports (Optional)

To update the HTML versions of the notebooks after changes to the implementation, run:

```bash
jupyter nbconvert --to html rfm.ipynb churn.ipynb clv.ipynb
```

This command exports the saved notebook contents, including existing outputs, without re-executing the analyses.

## Version Control

The notebooks, HTML exports, SQL scripts, figures, summary tables and validated demonstration CSV snapshots are retained under version control as appropriate.

The following local files and directories should be excluded through the repository's `.gitignore`:

```gitignore
# Local database credentials
local_config.py

# Python cache files
__pycache__/
*.pyc

# Jupyter checkpoint directories
.ipynb_checkpoints/
```

The three analytical CSV snapshots in `dashboard/data/` must remain available in the repository, as they allow the dashboard to operate independently of the underlying transactional database.