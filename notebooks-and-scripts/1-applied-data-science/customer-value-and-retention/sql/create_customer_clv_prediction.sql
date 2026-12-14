CREATE SCHEMA IF NOT EXISTS analytics;

CREATE TABLE IF NOT EXISTS analytics.customer_clv_prediction (
    snapshot_date DATE NOT NULL,
    customer_id INTEGER NOT NULL,
    cluster INTEGER NOT NULL,
    segment TEXT NOT NULL,
    customer_profit DOUBLE PRECISION NOT NULL,
    annual_profit DOUBLE PRECISION NOT NULL,
    churn_probability DOUBLE PRECISION NOT NULL,
    segment_discount_rate DOUBLE PRECISION NOT NULL,
    constructed_clv DOUBLE PRECISION NOT NULL,
    predicted_clv DOUBLE PRECISION NOT NULL,
    residual DOUBLE PRECISION NOT NULL,
    prediction_source TEXT NOT NULL,

    PRIMARY KEY (snapshot_date, customer_id),

    FOREIGN KEY (customer_id)
        REFERENCES sales.customer (customerid),

    CHECK (churn_probability BETWEEN 0 AND 1),
    CHECK (segment_discount_rate > 0)
);