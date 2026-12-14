"""Load and validate the persisted customer analytics snapshots."""

import os
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RFM_SNAPSHOT = "2025-06-30"
SCORING_SNAPSHOT = "2024-06-30"
CALIBRATION_START = "2022-05-30"
CALIBRATION_YEARS = (
    pd.Timestamp(SCORING_SNAPSHOT) - pd.Timestamp(CALIBRATION_START)
).days / 365.25

TABLES = {
    "customer_segmentation": (
        "customer-segmentation.csv", RFM_SNAPSHOT,
        ["customer_id", "recency", "frequency", "monetary", "cluster",
         "segment", "omega_recency", "omega_frequency", "omega_monetary",
         "rfm_score", "rfm_normalized_score"]
    ),
    "customer_churn_prediction": (
        "customer-churn-prediction.csv", SCORING_SNAPSHOT,
        ["customer_id", "recency", "frequency", "monetary", "average_latency",
         "cluster", "segment", "rfm_normalized_score", "rfm_churn_rule",
         "returned_in_validation", "churn", "churn_probability",
         "churn_prediction", "prediction_source"]
    ),
    "customer_clv_prediction": (
        "customer-clv-prediction.csv", SCORING_SNAPSHOT,
        ["customer_id", "cluster", "segment", "customer_profit", "annual_profit",
         "churn_probability", "segment_discount_rate", "constructed_clv",
         "predicted_clv", "residual", "prediction_source"]
    ),
}


def database_url():
    """Read database credentials from environment or the project configuration."""
    config = {}
    config_path = PROJECT_ROOT.parent / "local_config.py"
    if config_path.is_file():
        config = runpy.run_path(str(config_path))
    user = os.getenv("DB_USER", config.get("DB_USER"))
    password = os.getenv("DB_PASSWORD", config.get("DB_PASSWORD"))
    if not user or password is None:
        raise ValueError("Set DB_USER and DB_PASSWORD or configure local_config.py in the parent directory.")
    return URL.create(
        "postgresql+psycopg2",
        username=user,
        password=password,
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        database=os.getenv("DB_NAME", "adventureworks"),
    )


def csv_path(table):
    """Resolve the notebook export, accepting the earlier churn filename."""
    path = DATA_DIR / TABLES[table][0]
    if table == "customer_churn_prediction" and not path.exists():
        alternative = DATA_DIR / "customer-churn.csv"
        if alternative.exists():
            return alternative
    return path


def validate_table(df, table):
    """Validate required fields, snapshot, identifiers and numerical domains."""
    filename, snapshot, columns = TABLES[table]
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"{filename}: missing fields {', '.join(sorted(missing))}. Export the revised notebook results.")
    if df.empty:
        raise ValueError(f"{table}: no rows for the required snapshot {snapshot}.")
    out = df.copy()
    if "snapshot_date" in out:
        dates = pd.to_datetime(out["snapshot_date"], errors="raise").dt.strftime("%Y-%m-%d")
        if not dates.eq(snapshot).all():
            raise ValueError(f"{table}: expected snapshot {snapshot}.")
    out["snapshot_date"] = snapshot
    if out[columns].isna().any().any():
        raise ValueError(f"{table}: required fields contain missing values.")
    numeric = [c for c in columns if c not in ("segment", "prediction_source")]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(out[numeric].to_numpy(dtype=float)).all():
        raise ValueError(f"{table}: non-finite numerical values.")
    if not out["customer_id"].is_unique:
        raise ValueError(f"{table}: duplicated customer identifiers.")
    for col in ("customer_id", "cluster", "recency", "frequency"):
        if col in out and not (out[col].ge(0) & out[col].mod(1).eq(0)).all():
            raise ValueError(f"{table}: invalid {col} values.")
    if not out["segment"].astype(str).str.strip().ne("").all():
        raise ValueError(f"{table}: empty segment names.")
    if "churn_probability" in out:
        if not out["churn_probability"].between(0, 1).all():
            raise ValueError(
                f"{table}: churn_probability outside [0, 1]."
            )

    if "rfm_normalized_score" in out:
        tolerance = 1e-12

        if not out["rfm_normalized_score"].between(
            -tolerance, 1 + tolerance
        ).all():
            raise ValueError(
                f"{table}: rfm_normalized_score outside [0, 1]."
            )

        out["rfm_normalized_score"] = (
            out["rfm_normalized_score"].clip(0, 1)
        )
    if "prediction_source" in out and not out["prediction_source"].isin(
        ["Out-of-Fold", "Held-Out Test"]
    ).all():
        raise ValueError(f"{table}: unrecognised prediction source.")
    if table == "customer_churn_prediction":
        for col in ("rfm_churn_rule", "returned_in_validation", "churn", "churn_prediction"):
            if not out[col].isin([0, 1]).all():
                raise ValueError(f"{table}: invalid binary field {col}.")
        if not (out["churn"] + out["returned_in_validation"]).eq(1).all():
            raise ValueError("Churn and return indicators are inconsistent.")
    if table == "customer_clv_prediction":
        if not out["segment_discount_rate"].gt(0).all():
            raise ValueError("CLV discount rates must be positive.")
        expected = out["annual_profit"] * (1 - out["churn_probability"]) / (
            out["segment_discount_rate"] + out["churn_probability"]
        )
        if not np.allclose(out["constructed_clv"], expected, rtol=1e-7, atol=1e-5):
            raise ValueError("CLV values do not match the revised valuation formula.")
        if not np.allclose(out["annual_profit"], out["customer_profit"] / CALIBRATION_YEARS, rtol=1e-7, atol=1e-5):
            raise ValueError("Annual profit does not match the calibration window.")
        if not np.allclose(out["residual"], out["constructed_clv"] - out["predicted_clv"], rtol=1e-7, atol=1e-5):
            raise ValueError("CLV residuals are inconsistent.")
    return out[["snapshot_date", *columns]].sort_values("customer_id").reset_index(drop=True)


def validate_scoring_pair(churn, clv):
    """Check that the two scoring outputs refer to the same historical cohort."""
    fields = ["customer_id", "cluster", "segment", "churn_probability", "prediction_source"]
    paired = churn[fields].merge(clv[fields], on="customer_id", how="outer",
                                 suffixes=("_churn", "_clv"), indicator=True,
                                 validate="one_to_one")
    if not paired["_merge"].eq("both").all():
        raise ValueError("Churn and CLV customer populations do not match.")
    for col in ("cluster", "segment", "prediction_source"):
        if not paired[f"{col}_churn"].eq(paired[f"{col}_clv"]).all():
            raise ValueError(f"Churn and CLV disagree on {col}.")
    if not np.allclose(paired["churn_probability_churn"], paired["churn_probability_clv"], rtol=1e-10, atol=1e-12):
        raise ValueError("Churn probabilities differ between the churn and CLV outputs.")


def load_all_data(source):
    """Load the three fixed snapshots without mixing data sources."""
    if source == "CSV":
        frames = []
        for table in TABLES:
            path = csv_path(table)
            if not path.is_file():
                raise ValueError(f"Missing {path.name}. Place the published CSV snapshots in dashboard/data/ or regenerate them with export_snapshots.py.")
            frames.append(validate_table(pd.read_csv(path), table))
    elif source == "PostgreSQL":
        engine = create_engine(database_url(), connect_args={"connect_timeout": 5})
        try:
            with engine.connect().execution_options(isolation_level="REPEATABLE READ") as conn:
                with conn.begin():
                    conn.exec_driver_sql("SET TRANSACTION READ ONLY")
                    frames = []
                    for table, (_, snapshot, columns) in TABLES.items():
                        # Identifiers are fixed in TABLES; the date is bound separately.
                        query = text(f"SELECT snapshot_date, {', '.join(columns)} FROM analytics.{table} WHERE snapshot_date = :snapshot_date")
                        frame = pd.read_sql(query, conn, params={"snapshot_date": snapshot})
                        frames.append(validate_table(frame, table))
        finally:
            engine.dispose()
    else:
        raise ValueError("Unknown data source.")
    validate_scoring_pair(frames[1], frames[2])
    return tuple(frames)
