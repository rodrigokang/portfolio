from pyspark.sql import functions as F
from pyspark.sql.window import Window


def transform_reviews(reviews):
    """
    Deduplicate and transform customer reviews.

    Inputs:
        reviews (DataFrame): Bronze customer reviews.

    Outputs:
        silver_reviews (DataFrame): Cleaned customer reviews.
    """

    review_key = ["user_id", "asin", "timestamp"]

    comparison_fields = [
        "parent_asin",
        "rating",
        "title",
        "text",
        "images",
        "verified_purchase",
    ]

    review_window = Window.partitionBy(*review_key).orderBy(
        F.desc("helpful_vote"),
        F.length("text").desc(),
        F.length("title").desc(),
        F.asc("text"),
        F.asc("title"),
    )

    unique_reviews = (
        reviews
        .select(
            *review_key,
            *comparison_fields,
            "helpful_vote",
        )
        .withColumn(
            "row_number",
            F.row_number().over(review_window),
        )
        .filter(F.col("row_number") == 1)
        .drop("row_number")
    )

    silver_reviews = unique_reviews.select(
        F.sha2(
            F.to_json(F.struct(*review_key)), 256
        ).alias("review_id"),
        "user_id",
        "asin",
        "parent_asin",
        F.col("rating").cast("int").alias("rating"),
        F.when(
            ~F.col("title").rlike(r"^\s*$"),
            F.col("title"),
        ).alias("title"),
        F.when(
            ~F.col("text").rlike(r"^\s*$"),
            F.col("text"),
        ).alias("text"),
        F.expr(
            "TIMESTAMP_MILLIS(timestamp)"
        ).alias("review_timestamp"),
        "helpful_vote",
        "verified_purchase",
        "images",
    )

    return silver_reviews


def transform_products(products):
    """
    Clean and transform product metadata.

    Inputs:
        products (DataFrame): Bronze product metadata.

    Outputs:
        silver_products (DataFrame): Cleaned product metadata.
    """

    silver_products = products.select(
        "parent_asin",
        "main_category",
        F.when(
            ~F.col("title").rlike(r"^\s*$"),
            F.col("title"),
        ).alias("title"),
        F.when(
            ~F.col("store").rlike(r"^\s*$"),
            F.col("store"),
        ).alias("store"),
        "average_rating",
        "rating_number",
        F.expr("TRY_CAST(price AS DOUBLE)").alias("price"),
        "categories",
        "features",
        "description",
        "details",
        "images",
        "videos",
    )

    return silver_products