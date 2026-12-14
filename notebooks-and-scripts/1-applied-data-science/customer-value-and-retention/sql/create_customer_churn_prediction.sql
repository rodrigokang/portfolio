CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS analytics.customer_churn_prediction (
    snapshot_date DATE NOT NULL,
    customer_id INTEGER NOT NULL,
    recency INTEGER NOT NULL,
    frequency INTEGER NOT NULL,
    monetary DOUBLE PRECISION NOT NULL,
    average_latency DOUBLE PRECISION NOT NULL,
    cluster INTEGER NOT NULL,
    segment TEXT NOT NULL,
    rfm_normalized_score DOUBLE PRECISION NOT NULL,
    rfm_churn_rule INTEGER NOT NULL,
    returned_in_validation INTEGER NOT NULL,
    churn INTEGER NOT NULL,
    churn_probability DOUBLE PRECISION NOT NULL,
    churn_prediction INTEGER NOT NULL,
    prediction_source TEXT NOT NULL,

    PRIMARY KEY (snapshot_date, customer_id),

    FOREIGN KEY (customer_id)
        REFERENCES sales.customer (customerid),

    CHECK (rfm_churn_rule IN (0, 1)),
    CHECK (returned_in_validation IN (0, 1)),
    CHECK (churn IN (0, 1)),
    CHECK (churn_prediction IN (0, 1)),
    CHECK (churn_probability BETWEEN 0 AND 1),
    CHECK (churn + returned_in_validation = 1)
);