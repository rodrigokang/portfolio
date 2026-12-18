import json

from pyspark.sql import functions as F

from customer_feedback import config
from customer_feedback.spark import create_spark_session

from customer_feedback.analytics import (
    metric_fields,
    select_priority_products,
)


def main():

    spark = create_spark_session("Customer Feedback - Serving Export")
    spark.conf.set("spark.sql.session.timeZone", "UTC")

    try:

        product_metrics = spark.read.format("delta").load(
            config.gold_product_metrics_path.as_uri()
        )

        monthly_metrics = spark.read.format("delta").load(
            config.gold_product_monthly_metrics_path.as_uri()
        )

        summary = product_metrics.agg(
            F.count("*").alias("product_count"),
            *[
                F.sum(field).alias(field)
                for field in metric_fields
            ],
        ).first().asDict()

        summary["average_rating"] = (
            summary["rating_sum"] / summary["review_count"]
        )

        summary["low_rating_pct"] = (
            100.0 * summary["low_rating_count"]
            / summary["review_count"]
        )

        summary["high_rating_pct"] = (
            100.0 * summary["high_rating_count"]
            / summary["review_count"]
        )

        priority_products = select_priority_products(
            product_metrics,
            min_reviews=config.min_reviews,
            max_products=config.max_products,
        )

        priority_df = priority_products.toPandas()

        priority_ids = priority_df["parent_asin"].tolist()

        monthly_df = (
            monthly_metrics
            .filter(F.col("parent_asin").isin(priority_ids))
            .orderBy("parent_asin", "review_month")
            .toPandas()
        )

    finally:
        spark.stop()

    with (config.semantic_dir / "manifest.json").open(
        "r", encoding="utf-8"
    ) as file:
        manifest = json.load(file)

    if sorted(priority_ids) != manifest["product_ids"]:
        raise ValueError(
            "Priority products and semantic index do not match."
        )

    summary["priority_product_count"] = len(priority_df)
    summary["min_reviews"] = config.min_reviews

    config.serving_dir.mkdir(parents=True, exist_ok=True)

    with (config.serving_dir / "summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    priority_df.to_csv(
        config.serving_dir / "priority_products.csv",
        index=False,
    )

    monthly_df.to_csv(
        config.serving_dir / "priority_product_monthly_metrics.csv",
        index=False,
    )

    print("Serving Data Export")
    print("<>" * 36)
    print(f"Reviewed products: {summary['product_count']:,}")
    print(f"Total reviews: {summary['review_count']:,}")
    print(f"Priority products: {len(priority_df):,}")
    print(f"Monthly records: {len(monthly_df):,}")
    print(f"Output directory: {config.serving_dir}")
    print()
    print("Serving data exported successfully.")


if __name__ == "__main__":
    main()