# Customer Value and Retention

Part of *Data Science Across Domains*.

This project combines customer segmentation, churn prediction and economic valuation to support customer management and retention planning in a non-contractual retail setting. Using transactional data from the AdventureWorks sample database, it develops an analytical workflow from SQL data extraction and statistical modelling to the persistence of customer-level results in PostgreSQL and their presentation through an interactive dashboard.

The objective is to identify differences in purchasing behaviour, estimate the risk of customer inactivity and assess economic contribution. The results support commercial prioritisation rather than establish the effectiveness of retention interventions.

## Analytical components

| Analysis | Approach | Purpose |
|:---:|:---:|:---:|
| [Customer segmentation](rfm.ipynb) | RFM analysis, K-Means and variance-weighted scoring | Identify behavioural segments and prioritise customers within each segment. |
| [Churn prediction](churn.ipynb) | Supervised classification, probability calibration and ranking evaluation | Estimate the probability of purchasing inactivity over the following year. |
| [Customer lifetime value estimation](clv.ipynb) | Historical profitability, estimated retention probabilities and segment-specific discount rates | Assess economic value under explicit valuation assumptions. |

The descriptive RFM analysis covers 19,119 customers as at 30 June 2025. The churn and CLV analyses use a separate historical cohort of 6,206 customers as at 30 June 2024, with churn outcomes observed over the following year. These populations are not combined into a single customer ranking.

The analysis identifies nine behavioural segments. The calibrated XGBoost churn model achieves a held-out ROC AUC of 0.8641 and an Average Precision of 0.6966. Reviewing the 10% of test customers with the highest estimated risk captures 46.98% of observed churners. The economic analysis also identifies high-spending segments with negative estimated gross product profitability, illustrating why expenditure alone is not sufficient to assess customer value.

CLV is a conditional economic valuation, not a validated forecast of realised future profit. The accompanying regression experiment evaluates whether supervised learning can approximate this valuation; its predictions are not used as the primary economic indicator in the dashboard. Churn performance is assessed within a historical cohort rather than through independent out-of-time validation.

## Project structure

```text
customer-value-and-retention/
├── README.md
├── requirements.txt
├── local_config.py             # Local configuration; not committed
├── rfm.ipynb
├── rfm.html
├── churn.ipynb
├── churn.html
├── clv.ipynb
├── clv.html
├── data/
│   ├── adventure-works-db/     # Database installation files and source data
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
    ├── export_snapshots.py
    ├── data/                   # Validated analytical CSV snapshots
    └── ...
```

The notebooks contain the complete analytical implementations, and their HTML exports provide a readable record of the executed analyses. The output directories contain the figures and summary tables used in the portfolio write-up. The SQL scripts define the persistent analytical tables and are executed by the corresponding notebooks.

## Analytical workflow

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

PostgreSQL is the authoritative store of analytical results. The export script provides a portable representation of the persisted snapshots, allowing the dashboard to operate independently of the database. The application neither trains models nor modifies the analytical tables.

## Explore the results

The notebooks can be reviewed directly in the repository or through their HTML exports in the portfolio. To explore the interactive results, run the dashboard from the root of this implementation directory:

```bash
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) and use the demonstration credentials:

| Field | Value |
|:---:|:---:|
| Username | `demo` |
| Password | `portfolio` |

The CSV snapshots included in `dashboard/data/` are sufficient to run the dashboard. No PostgreSQL installation, database restoration, notebook execution or snapshot export is required for this purpose.

For details of the application, its indicators, limitations and module structure, see the [dashboard documentation](dashboard/README.md).

## Reproduce the analytical workflow

The following steps are required only when reproducing or modifying the analyses. All commands are intended to be run from the root of this implementation directory unless otherwise indicated.

### 1. Python environment

The implementation was developed using Python 3.13. A dedicated environment is recommended. For example, using Conda:

```bash
conda create -n customer-value-and-retention python=3.13
conda activate customer-value-and-retention
python -m pip install -r requirements.txt
```

A single `requirements.txt` covers the notebooks, PostgreSQL access, visualisations, HTML exports and dashboard. Skip the installation steps if the environment is already configured.

### 2. Database preparation

Install PostgreSQL and prepare an AdventureWorks database named `adventureworks`. The supplied PostgreSQL installation script and accompanying CSV files are located in `data/adventure-works-db/`. The installation script uses relative paths when importing CSV files, so run it from that directory.

For a fresh local database, with a PostgreSQL role authorised to create the database and install the required extensions:

```bash
psql -U postgres -d postgres -c "CREATE DATABASE adventureworks;"
cd data/adventure-works-db
psql -U postgres -d adventureworks -v ON_ERROR_STOP=1 -f install.sql
cd ../..
```

If the database has already been installed, skip these commands. Use the supplied version of the data to reproduce the documented historical snapshots. The [entity-relationship diagram](data/customer-analytics-erd.png) provides a reference for the tables used in the analytical queries.

Create a local file named `local_config.py` in the root of the implementation directory:

```python
DB_USER = "your_database_user"
DB_PASSWORD = "your_database_password"
```

The notebooks connect to PostgreSQL at `localhost:5432` using the database `adventureworks`. The configured role must be able to read the transactional tables and create and write the analytical tables in the `analytics` schema. Keep `local_config.py` out of version control.

### 3. Execute the notebooks

Launch JupyterLab from the implementation directory:

```bash
jupyter lab
```

Run the notebooks in the following order using the configured Python environment:

1. `rfm.ipynb`
2. `churn.ipynb`
3. `clv.ipynb`

The CLV analysis depends on the persisted churn probabilities and segment assignments. If the churn analysis is updated, regenerate the CLV results before exporting the snapshots.

The notebooks generate their respective figures and summary tables and persist customer-level results in PostgreSQL:

| PostgreSQL table | Reference date | Customers |
|:---:|:---:|:---:|
| `analytics.customer_segmentation` | 2025-06-30 | 19,119 |
| `analytics.customer_churn_prediction` | 2024-06-30 | 6,206 |
| `analytics.customer_clv_prediction` | 2024-06-30 | 6,206 |

### 4. Export analytical snapshots

After the notebooks have completed, run:

```bash
python dashboard/export_snapshots.py
```

The script retrieves the persisted results in a read-only transaction, checks data integrity and consistency, and writes the following files to `dashboard/data/`:

```text
customer-segmentation.csv
customer-churn-prediction.csv
customer-clv-prediction.csv
```

These are the snapshots consumed by the dashboard. When regenerating results, retain all three validated exports together. Launch the application using `streamlit run dashboard/app.py` and use **Refresh data** if it is already running.

### 5. Regenerate the notebook HTML exports (optional)

To update the rendered notebooks after changes to the implementation, run:

```bash
jupyter nbconvert --to html rfm.ipynb churn.ipynb clv.ipynb
```

This exports the saved notebook contents, including existing outputs, without re-executing the analyses.

## Version control

Keep the notebooks, HTML exports, SQL scripts, figures, summary tables and validated demonstration CSV snapshots under version control as appropriate. Exclude local credentials, Python cache files and Jupyter checkpoint directories. The dashboard requires the three published CSV snapshots but does not require access to the underlying transactional database.
