import argparse

from time import perf_counter

from pyspark.sql import functions as F

from customer_feedback import config

from customer_feedback.spark import create_spark_session

from customer_feedback.schemas import (
    reviews_schema,
    metadata_schema,
)

from customer_feedback.ingestion import ingest_jsonl

from customer_feedback.transformations import (
    transform_reviews,
    transform_products,
)

from customer_feedback.analytics import (
    metric_fields,
    build_product_monthly_metrics,
    build_product_metrics,
    select_priority_products,
)


def read_delta(spark, path):
    """
    Read a persisted Delta table.

    Inputs:
        spark (SparkSession): Active Spark session.
        path (Path): Delta table location.

    Outputs:
        df (DataFrame): Loaded Delta table.
    """

    return spark.read.format("delta").load(path.as_uri())


def write_delta(df, path, overwrite=False):
    """
    Persist a DataFrame as a Delta table.

    Inputs:
        df (DataFrame): DataFrame to persist.
        path (Path): Destination table location.
        overwrite (bool): Allow replacement of an existing table.

    Outputs:
        None.
    """

    mode = "overwrite" if overwrite else "errorifexists"

    df.write.format("delta").mode(mode).save(path.as_uri())

    print(f"Table written: {path.name}")


def run_bronze(spark, overwrite=False):
    """
    Ingest and validate the original JSONL data.

    Inputs:
        spark (SparkSession): Active Spark session.
        overwrite (bool): Allow replacement of existing tables.

    Outputs:
        None.
    """

    sources = [
        (
            config.reviews_path,
            reviews_schema,
            config.bronze_reviews_path,
            23_911_390,
        ),
        (
            config.metadata_path,
            metadata_schema,
            config.bronze_metadata_path,
            1_028_914,
        ),
    ]

    for source_path, schema, table_path, expected_count in sources:

        bronze = ingest_jsonl(
            spark,
            source_path,
            schema,
        )

        write_delta(bronze, table_path, overwrite)

        stored = read_delta(spark, table_path)

        summary = stored.agg(
            F.count("*").alias("record_count"),
            F.count(
                F.when(F.col("parse_error"), 1)
            ).alias("parse_errors"),
        ).first()

        if summary["record_count"] != expected_count:
            raise ValueError("Unexpected Bronze record count.")

        if summary["parse_errors"] != 0:
            raise ValueError("Parsing errors detected.")

        print(f"Records: {summary['record_count']:,}")
        print(f"Parsing errors: {summary['parse_errors']:,}")


def run_silver(spark, overwrite=False):
    """
    Transform and validate the Bronze tables.

    Inputs:
        spark (SparkSession): Active Spark session.
        overwrite (bool): Allow replacement of existing tables.

    Outputs:
        None.
    """

    reviews = read_delta(
        spark, config.bronze_reviews_path
    )

    products = read_delta(
        spark, config.bronze_metadata_path
    )

    write_delta(
        transform_reviews(reviews),
        config.silver_reviews_path,
        overwrite,
    )

    write_delta(
        transform_products(products),
        config.silver_products_path,
        overwrite,
    )

    silver_reviews = read_delta(
        spark, config.silver_reviews_path
    )

    silver_products = read_delta(
        spark, config.silver_products_path
    )

    review_summary = silver_reviews.agg(
        F.count("*").alias("record_count"),
        F.countDistinct("review_id").alias("distinct_keys"),
        F.count(
            F.when(F.col("review_timestamp").isNull(), 1)
        ).alias("missing_timestamps"),
    ).first()

    product_summary = silver_products.agg(
        F.count("*").alias("record_count"),
        F.countDistinct("parent_asin").alias("distinct_keys"),
    ).first()

    if review_summary["record_count"] != 23_668_864:
        raise ValueError("Unexpected Silver review count.")

    if product_summary["record_count"] != 1_028_914:
        raise ValueError("Unexpected Silver product count.")

    if review_summary["record_count"] != review_summary["distinct_keys"]:
        raise ValueError("Invalid review identifiers.")

    if product_summary["record_count"] != product_summary["distinct_keys"]:
        raise ValueError("Invalid product identifiers.")

    if review_summary["missing_timestamps"] != 0:
        raise ValueError("Missing review timestamps.")

    unmatched_reviews = silver_reviews.join(
        silver_products.select("parent_asin"),
        on="parent_asin",
        how="left_anti",
    ).count()

    if unmatched_reviews != 0:
        raise ValueError("Unmatched customer reviews detected.")

    print(f"Unique reviews: {review_summary['record_count']:,}")
    print(f"Unique products: {product_summary['record_count']:,}")
    print(f"Unmatched reviews: {unmatched_reviews:,}")


def run_gold(spark, overwrite=False):
    """
    Build and validate the analytical Delta tables.

    Inputs:
        spark (SparkSession): Active Spark session.
        overwrite (bool): Allow replacement of existing tables.

    Outputs:
        None.
    """

    reviews = read_delta(
        spark, config.silver_reviews_path
    )

    products = read_delta(
        spark, config.silver_products_path
    )

    monthly_metrics = build_product_monthly_metrics(reviews)

    write_delta(
        monthly_metrics,
        config.gold_product_monthly_metrics_path,
        overwrite,
    )

    monthly_metrics = read_delta(
        spark, config.gold_product_monthly_metrics_path
    )

    product_metrics = build_product_metrics(
        monthly_metrics,
        products,
    )

    write_delta(
        product_metrics,
        config.gold_product_metrics_path,
        overwrite,
    )

    product_metrics = read_delta(
        spark, config.gold_product_metrics_path
    )

    monthly_summary = monthly_metrics.agg(
        F.count("*").alias("record_count"),
        F.countDistinct(
            "parent_asin", "review_month"
        ).alias("distinct_keys"),
        *[
            F.sum(field).alias(field)
            for field in metric_fields
        ],
    ).first()

    product_summary = product_metrics.agg(
        F.count("*").alias("record_count"),
        F.countDistinct("parent_asin").alias("distinct_keys"),
        *[
            F.sum(field).alias(field)
            for field in metric_fields
        ],
    ).first()

    source_totals = reviews.agg(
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
    ).first()

    if monthly_summary["record_count"] != monthly_summary["distinct_keys"]:
        raise ValueError("Invalid product-month keys.")

    if product_summary["record_count"] != product_summary["distinct_keys"]:
        raise ValueError("Invalid product keys.")

    for field in metric_fields:

        if not (
            monthly_summary[field]
            == product_summary[field]
            == source_totals[field]
        ):
            raise ValueError(f"Inconsistent analytical metric: {field}")

    print(f"Product-month records: {monthly_summary['record_count']:,}")
    print(f"Product records: {product_summary['record_count']:,}")
    print("Aggregation consistency: Passed")


def prepare_corpus(spark):
    """
    Select priority products and construct the local document corpus.

    Inputs:
        spark (SparkSession): Active Spark session.

    Outputs:
        corpus_df (DataFrame): Local document corpus.
    """

    from customer_feedback.embeddings import build_corpus

    reviews = read_delta(
        spark, config.silver_reviews_path
    )

    product_metrics = read_delta(
        spark, config.gold_product_metrics_path
    )

    priority_products = select_priority_products(
        product_metrics,
        min_reviews=config.min_reviews,
        max_products=config.max_products,
    )

    corpus_df = build_corpus(
        reviews,
        priority_products,
        max_documents=config.max_documents,
    )

    return corpus_df


def run_semantic(corpus_df):
    """
    Generate, persist and validate semantic retrieval artifacts.

    Inputs:
        corpus_df (DataFrame): Local document corpus.

    Outputs:
        None.
    """

    from sentence_transformers import SentenceTransformer

    from customer_feedback.embeddings import (
        segment_documents,
        generate_embeddings,
        save_semantic_artifacts,
    )

    from customer_feedback.retrieval import load_semantic_artifacts

    model = SentenceTransformer(
        config.embedding_model_name,
        device="cpu",
    )

    chunks_df = segment_documents(
        corpus_df,
        model,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    embeddings = generate_embeddings(
        chunks_df,
        model,
        batch_size=config.embedding_batch_size,
    )

    manifest = save_semantic_artifacts(
        semantic_dir=config.semantic_dir,
        embeddings=embeddings,
        chunks_df=chunks_df,
        model=model,
        model_name=config.embedding_model_name,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        min_reviews=config.min_reviews,
        max_products=config.max_products,
    )

    load_semantic_artifacts(config.semantic_dir)

    print(f"Indexed products: {manifest['product_count']:,}")
    print(f"Indexed reviews: {manifest['review_count']:,}")
    print(f"Indexed segments: {manifest['chunk_count']:,}")
    print(f"Embedding dimension: {manifest['embedding_dimension']}")


def main():

    parser = argparse.ArgumentParser(
        description="Customer feedback data processing pipeline."
    )

    parser.add_argument(
        "--stage",
        choices=["bronze", "silver", "gold", "semantic", "all"],
        required=True,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of existing output tables and artifacts.",
    )

    args = parser.parse_args()

    stages = (
        ["bronze", "silver", "gold", "semantic"]
        if args.stage == "all"
        else [args.stage]
    )

    output_paths = {
        "bronze": [
            config.bronze_reviews_path,
            config.bronze_metadata_path,
        ],
        "silver": [
            config.silver_reviews_path,
            config.silver_products_path,
        ],
        "gold": [
            config.gold_product_metrics_path,
            config.gold_product_monthly_metrics_path,
        ],
        "semantic": [
            config.semantic_dir,
        ],
    }

    if not args.overwrite:

        for stage in stages:
            for path in output_paths[stage]:
                if path.exists():
                    raise FileExistsError(
                        f"Output already exists: {path}"
                    )

    print("Customer Feedback Pipeline")
    print("<>" * 36)
    print(f"Data directory: {config.data_dir}")
    print(f"Stages: {', '.join(stages)}")
    print()

    start = perf_counter()

    spark = create_spark_session("Customer Feedback - Pipeline")
    spark.conf.set("spark.sql.session.timeZone", "UTC")

    try:

        if "bronze" in stages:
            print("Bronze Layer")
            print("<>" * 36)
            run_bronze(spark, args.overwrite)
            print()

        if "silver" in stages:
            print("Silver Layer")
            print("<>" * 36)
            run_silver(spark, args.overwrite)
            print()

        if "gold" in stages:
            print("Gold Layer")
            print("<>" * 36)
            run_gold(spark, args.overwrite)
            print()

        if "semantic" in stages:
            corpus_df = prepare_corpus(spark)

    finally:
        spark.stop()

    if "semantic" in stages:
        print("Semantic Indexing")
        print("<>" * 36)
        run_semantic(corpus_df)
        print()

    elapsed = perf_counter() - start

    print("<>" * 36)
    print(f"Execution time: {elapsed:.2f} s")
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()