# Customer Value and Retention Dashboard

Interactive dashboard for the **Customer Value and Retention** project, part of *Data Science Across Domains*.

The application uses Streamlit and Plotly to explore customer segmentation, churn risk and economic value. It presents precomputed analytical results through interactive filters, segment profiles and customer-level review tables, supporting commercial prioritisation without retraining models or requiring a database connection.

## Architecture

The analytical notebooks extract transactional data from AdventureWorks and persist their results in PostgreSQL. The export script validates the analytical tables and writes three CSV snapshots, which are the only data inputs required by the dashboard.

```mermaid
flowchart TD
    A[AdventureWorks - Transactional data]
    A --> R[rfm.ipynb]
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
    S --> T1[Customer Segmentation]
    S --> T2[Churn Prediction]
    S --> T3[Customer Lifetime Value]
```

PostgreSQL remains the authoritative store of analytical results, while the CSV files provide a portable representation of the same snapshots. This separation allows the dashboard to run independently of the database and the analytical notebooks.

## Analytical scope

The dashboard presents two distinct historical reference dates:

| Analysis | Reference date | Customers |
|---|---|---:|
| RFM segmentation | 2025-06-30 | 19,119 |
| Churn prediction | 2024-06-30 | 6,206 |
| Customer lifetime value | 2024-06-30 | 6,206 |

RFM describes the full historical customer base as at 30 June 2025. Churn and CLV refer to customers observed during the calibration period from 30 May 2022 to 29 June 2024, with churn outcomes observed over the following year (30 June 2024 to 29 June 2025).

The two snapshots are not combined into a single customer ranking. The churn estimates and economic valuations are retrospective analytical results, not current operational forecasts.

### Executive Snapshot

Provides an overview of the full customer base, the scoring cohort, mean estimated churn probability and total constructed CLV, with the corresponding reference dates explicitly identified.

### Customer Segmentation

Explores customer groups based on recency, frequency and monetary expenditure (RFM), including segment composition, purchasing profiles and normalised RFM scores. Customers can be filtered by segment and score range.

The segment playbook describes potential commercial actions based on purchasing behaviour. High expenditure or a high RFM score does not necessarily imply high profitability.

### Churn Prediction

Explores calibrated individual churn probabilities, observed purchasing inactivity, risk groups and customer-level retention review priorities. Customers can be filtered by segment and risk level.

Spend exposure is calculated as:

```text
spend_exposure = (monetary / calibration_years) * churn_probability
```

The calibration duration is 762/365.25 years. Spend exposure is a historical expenditure-based screening proxy, not a forecast of lost revenue or incremental campaign benefit.

Risk bands use probability thresholds of 40% and 70%. Individual exposure-based review rules use the 75th percentile of spend exposure in the full scoring cohort. Rank groups are recalculated within the filtered population, with D1 representing the highest estimated risk. Comparisons of estimated and observed churn across these groups are descriptive and combine out-of-fold and held-out scores.

### Customer Lifetime Value

Constructed CLV is the primary economic valuation. It combines annualised historical profit, individual churn probability and a heuristic segment-specific annual discount rate:

```text
constructed_clv = annual_profit * (1 - churn_probability)
                  / (segment_discount_rate + churn_probability)
```

Negative valuations are retained, and no additional churn adjustment is applied. Customers can be filtered by segment and the sign of their economic valuation.

Customer review tiers use the 75th percentile among positive CLV customers in the full scoring cohort and a churn probability threshold of 40%. These thresholds are illustrative screening rules, not optimised campaign policies.

The regression experiment is presented separately, using the full held-out test population to assess approximation accuracy. Regression predictions are not used for commercial prioritisation.

The constructed CLV is conditional on standard product costs, constant annual profitability and retention, and heuristic discount rates. It has not been independently validated against realised future profit. Retention decisions would also require estimates of intervention costs and incremental campaign effectiveness.

## Project structure

```text
dashboard/
├── app.py
├── auth_helpers.py
├── export_snapshots.py
├── README.md
├── .gitignore
├── assets/
│   └── styles.css
├── data/
│   ├── customer-segmentation.csv
│   ├── customer-churn-prediction.csv
│   └── customer-clv-prediction.csv
├── ui/
│   ├── __init__.py
│   └── assets_loader.py
└── utils/
    ├── __init__.py
    ├── charts.py
    ├── data_loader.py
    └── formatters.py
```

| Component | Responsibility |
|---|---|
| `app.py` | Application layout, filters, indicators, visualisations and caching. |
| `auth_helpers.py` | Demonstration login and session management. |
| `export_snapshots.py` | Export validated analytical results from PostgreSQL to CSV. |
| `utils/data_loader.py` | Data access, schema validation and cross-table consistency checks. |
| `utils/charts.py` | Reusable Plotly visualisations. |
| `utils/formatters.py` | Numerical formatting and churn risk classification. |
| `ui/` and `assets/` | Stylesheet loading and visual presentation. |
| `data/` | Published analytical snapshots required by the dashboard. |

## Run locally

From the parent `customer-value-and-retention` directory, install the shared project dependencies and launch the application:

```bash
python -m pip install -r requirements.txt
streamlit run dashboard/app.py
```

If the project environment is already configured, skip the installation step. Alternatively, from the `dashboard` directory, run `streamlit run app.py`.

Open [http://localhost:8501](http://localhost:8501) in a browser and use the demonstration credentials:

| Field | Value |
|---|---|
| Username | `demo` |
| Password | `portfolio` |

The login is for demonstration purposes only and is not production authentication.

The three CSV files included in `dashboard/data/` are sufficient to run the application. **No PostgreSQL installation, database credentials, AdventureWorks restoration, notebook execution or snapshot export is required for the demonstration.**

Use the sidebar's **Refresh data** button after replacing the CSV files to clear the five-minute Streamlit cache. The **Sign Out** button ends the demonstration session.

## Refresh analytical snapshots (development only)

This procedure is required only when regenerating the analytical results, not when viewing the dashboard.

| PostgreSQL table | Published CSV file |
|---|---|
| `analytics.customer_segmentation` | `customer-segmentation.csv` |
| `analytics.customer_churn_prediction` | `customer-churn-prediction.csv` |
| `analytics.customer_clv_prediction` | `customer-clv-prediction.csv` |

The export script reads database credentials (`DB_USER` and `DB_PASSWORD`) from `local_config.py` in the parent project directory, unless the corresponding environment variables are set. The default connection uses `localhost`, port `5432` and database `adventureworks`. These settings can be overridden through `DB_HOST`, `DB_PORT` and `DB_NAME`. A database role with read-only access to the analytical tables is recommended.

After updating the relevant analytical notebooks and their PostgreSQL tables, run the following command from the parent project directory:

```bash
python dashboard/export_snapshots.py
```

Alternatively, from the `dashboard` directory:

```bash
python export_snapshots.py
```

The script queries the fixed reference dates in a read-only transaction, validates the results and replaces the three canonical CSV snapshots in `dashboard/data/`. If the churn results change, regenerate the dependent CLV results before exporting. The script does not train models or modify the database.

Validation includes required fields, unique customer identifiers, numerical domains, the CLV valuation formula, annualised profit, residuals and agreement between the churn and CLV populations, segment assignments and probabilities.

For the current snapshots, the expected output is:

```text
customer-segmentation.csv: 19,119 customers
customer-churn-prediction.csv: 6,206 customers
customer-clv-prediction.csv: 6,206 customers
```

Commit all three updated CSV files to the repository so that the dashboard remains independently reproducible. Do not commit database credentials or private data. Earlier exports from the original analytical implementation should not be used.
