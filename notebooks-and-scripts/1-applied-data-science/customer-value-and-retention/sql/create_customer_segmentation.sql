CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS analytics.customer_segmentation (
    snapshot_date DATE NOT NULL,
    customer_id INTEGER NOT NULL,
    recency INTEGER NOT NULL,
    frequency INTEGER NOT NULL,
    monetary DOUBLE PRECISION NOT NULL,
    cluster INTEGER NOT NULL,
    segment TEXT NOT NULL,
    omega_recency DOUBLE PRECISION NOT NULL,
    omega_frequency DOUBLE PRECISION NOT NULL,
    omega_monetary DOUBLE PRECISION NOT NULL,
    rfm_score DOUBLE PRECISION NOT NULL,
    rfm_normalized_score DOUBLE PRECISION NOT NULL,

    PRIMARY KEY (snapshot_date, customer_id),

    FOREIGN KEY (customer_id)
        REFERENCES sales.customer (customerid)
);