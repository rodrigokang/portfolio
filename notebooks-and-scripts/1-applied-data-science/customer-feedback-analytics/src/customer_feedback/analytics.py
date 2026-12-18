from pyspark.sql import functions as F


metric_fields = [
    "review_count",
    "rating_sum",
    "low_rating_count",
    "high_rating_count",
    "verified_purchase_count",
    "text_review_count",
]


def build_product_monthly_metrics(reviews):
    """
    Aggregate customer review metrics by product and month.

    Inputs:
        reviews (DataFrame): Silver customer reviews.

    Outputs:
        product_monthly_metrics (DataFrame): Monthly product metrics.
    """

    product_monthly_metrics = (
        reviews.select(
            "parent_asin",
            F.trunc(
                F.to_date("review_timestamp"), "month"
            ).alias("review_month"),
            "rating",
            "verified_purchase",
            "text",
        )
        .groupBy("parent_asin", "review_month")
        .agg(
            F.count("*").alias("review_count"),
            F.sum("rating").alias("rating_sum"),
            F.count(
                F.when(F.col("rating") <= 2, 1)
            ).alias("low_rating_count"),
            F.count(
                F.when(F.col("rating") >= 4, 1)
            ).alias("high_rating_count"),
            F.count(
                F.when(F.col("verified_purchase"), 1)
            ).alias("verified_purchase_count"),
            F.count("text").alias("text_review_count"),
        )
    )

    return product_monthly_metrics


def build_product_metrics(product_monthly_metrics, products):
    """
    Aggregate monthly metrics and enrich them with product metadata.

    Inputs:
        product_monthly_metrics (DataFrame): Monthly product metrics.
        products (DataFrame): Silver product metadata.

    Outputs:
        product_metrics (DataFrame): Product-level analytical metrics.
    """

    product_metrics = (
        product_monthly_metrics.groupBy("parent_asin")
        .agg(
            *[
                F.sum(field).alias(field)
                for field in metric_fields
            ]
        )
        .withColumn(
            "average_rating",
            F.col("rating_sum") / F.col("review_count"),
        )
        .withColumn(
            "low_rating_pct",
            100.0 * F.col("low_rating_count") / F.col("review_count"),
        )
        .withColumn(
            "high_rating_pct",
            100.0 * F.col("high_rating_count") / F.col("review_count"),
        )
        .join(
            products.select(
                "parent_asin",
                F.col("title").alias("product_title"),
                "main_category",
                "store",
            ),
            on="parent_asin",
            how="inner",
        )
    )

    return product_metrics


def select_priority_products(
    product_metrics,
    min_reviews=1000,
    max_products=10,
):
    """
    Identify products requiring further customer feedback analysis.

    Inputs:
        product_metrics (DataFrame): Product-level analytical metrics.
        min_reviews (int): Minimum number of customer reviews.
        max_products (int): Maximum number of selected products.

    Outputs:
        priority_products (DataFrame): Ranked priority products.
    """

    if min_reviews < 1 or max_products < 1:
        raise ValueError("Invalid product selection parameters.")

    priority_products = (
        product_metrics
        .filter(F.col("review_count") >= min_reviews)
        .orderBy(
            F.desc("low_rating_pct"),
            F.desc("review_count"),
            "parent_asin",
        )
        .limit(max_products)
    )

    return priority_products