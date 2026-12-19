import json

from datetime import date

import pytest

from pyspark.sql import SparkSession, functions as F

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
    build_product_monthly_metrics,
    build_product_metrics,
    select_priority_products,
)

from customer_feedback.embeddings import build_corpus


@pytest.fixture(scope="module")
def spark():
    """
    Initialise a lightweight Spark session for testing.
    """

    session = (
        SparkSession.builder
        .appName("Customer Feedback Tests")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    session.sparkContext.setLogLevel("ERROR")

    yield session

    session.stop()


def write_jsonl(path, records):
    """
    Write synthetic records to a JSONL file.

    Inputs:
        path (Path): Destination file.
        records (list): Synthetic records.

    Outputs:
        None.
    """

    with path.open("w", encoding="utf-8") as file:

        for record in records:
            file.write(json.dumps(record) + "\n")


@pytest.fixture
def bronze_reviews(spark, tmp_path):
    """
    Provide synthetic reviews including duplicate records.
    """

    records = [
        {
            "user_id": "U1",
            "asin": "A1",
            "parent_asin": "A",
            "timestamp": 1704067200000,
            "rating": 1,
            "title": "Poor adhesive",
            "text": "Tape failed.",
            "helpful_vote": 1,
            "verified_purchase": True,
        },
        {
            "user_id": "U1",
            "asin": "A1",
            "parent_asin": "A",
            "timestamp": 1704067200000,
            "rating": 1,
            "title": "Poor adhesive",
            "text": "The tape did not hold.",
            "helpful_vote": 4,
            "verified_purchase": True,
        },
        {
            "user_id": "U2",
            "asin": "A1",
            "parent_asin": "A",
            "timestamp": 1704067200000,
            "rating": 5,
            "title": "",
            "text": "   ",
            "helpful_vote": 0,
            "verified_purchase": False,
        },
        {
            "user_id": "U3",
            "asin": "A1",
            "parent_asin": "A",
            "timestamp": 1706745600000,
            "rating": 3,
            "title": "Average",
            "text": "Average performance.",
            "helpful_vote": 1,
            "verified_purchase": True,
        },
        {
            "user_id": "U4",
            "asin": "B1",
            "parent_asin": "B",
            "timestamp": 1704067200000,
            "rating": 2,
            "title": "Poor quality",
            "text": "The product failed.",
            "helpful_vote": 0,
            "verified_purchase": False,
        },
    ]

    path = tmp_path / "reviews.jsonl"

    write_jsonl(path, records)

    return ingest_jsonl(spark, path, reviews_schema)


@pytest.fixture
def bronze_products(spark, tmp_path):
    """
    Provide synthetic product metadata.
    """

    records = [
        {
            "parent_asin": "A",
            "title": "Product A",
            "main_category": "Beauty",
            "store": "Store A",
            "price": "12.50",
        },
        {
            "parent_asin": "B",
            "title": "Product B",
            "main_category": "Beauty",
            "store": " ",
            "price": "not available",
        },
    ]

    path = tmp_path / "metadata.jsonl"

    write_jsonl(path, records)

    return ingest_jsonl(spark, path, metadata_schema)


def test_ingestion(spark, tmp_path):

    path = tmp_path / "reviews.jsonl"

    path.write_text(
        '{"parent_asin": "A", "rating": 5}\n'
        '{invalid json}\n',
        encoding="utf-8",
    )

    reviews = ingest_jsonl(
        spark,
        path,
        reviews_schema,
    )

    records = reviews.select(
        "parse_error",
        "source_file",
    ).collect()

    assert len(records) == 2
    assert sum(row.parse_error for row in records) == 1
    assert all(row.source_file == path.name for row in records)


def test_transform_reviews(bronze_reviews):

    reviews = transform_reviews(bronze_reviews).select(
        "user_id",
        "review_id",
        "helpful_vote",
        "title",
        "text",
        F.to_date("review_timestamp").alias("review_date"),
    )

    records = {
        row.user_id: row
        for row in reviews.collect()
    }

    assert len(records) == 4

    assert len({
        row.review_id
        for row in records.values()
    }) == 4

    assert records["U1"].helpful_vote == 4
    assert records["U1"].text == "The tape did not hold."

    assert records["U2"].title is None
    assert records["U2"].text is None

    assert records["U3"].review_date == date(2024, 2, 1)


def test_transform_products(bronze_products):

    products = transform_products(bronze_products)

    records = {
        row.parent_asin: row
        for row in products.collect()
    }

    assert len(records) == 2

    assert records["A"].price == 12.50
    assert records["B"].price is None
    assert records["B"].store is None


def test_analytical_metrics(bronze_reviews, bronze_products):

    reviews = transform_reviews(bronze_reviews)
    products = transform_products(bronze_products)

    monthly_metrics = build_product_monthly_metrics(reviews)

    product_metrics = build_product_metrics(
        monthly_metrics,
        products,
    )

    monthly_records = monthly_metrics.collect()

    assert len(monthly_records) == 3

    assert sum(
        row.review_count
        for row in monthly_records
    ) == 4

    records = {
        row.parent_asin: row
        for row in product_metrics.collect()
    }

    product_a = records["A"]

    assert product_a.review_count == 3
    assert product_a.rating_sum == 9
    assert product_a.low_rating_count == 1
    assert product_a.high_rating_count == 1
    assert product_a.verified_purchase_count == 2
    assert product_a.text_review_count == 2

    assert product_a.average_rating == pytest.approx(3.0)

    assert product_a.low_rating_pct == pytest.approx(
        100 / 3
    )

    assert product_a.product_title == "Product A"

    assert records["B"].low_rating_pct == 100.0


def test_select_priority_products(spark):

    product_metrics = spark.createDataFrame(
        [
            ("A", 10, 50.0),
            ("B", 20, 50.0),
            ("C", 5, 100.0),
            ("D", 20, 50.0),
        ],
        ["parent_asin", "review_count", "low_rating_pct"],
    )

    priority = select_priority_products(
        product_metrics,
        min_reviews=10,
        max_products=3,
    )

    selected_ids = [
        row.parent_asin
        for row in priority.collect()
    ]

    assert selected_ids == ["B", "D", "A"]

    with pytest.raises(ValueError):

        select_priority_products(
            product_metrics,
            min_reviews=0,
        )


def test_build_corpus(spark, bronze_reviews):

    reviews = transform_reviews(bronze_reviews)

    priority_products = spark.createDataFrame(
        [("A", "Product A")],
        ["parent_asin", "product_title"],
    )

    corpus_df = build_corpus(
        reviews,
        priority_products,
        max_documents=10,
    )

    assert len(corpus_df) == 2
    assert corpus_df["review_id"].is_unique
    assert corpus_df["parent_asin"].eq("A").all()

    assert (
        "Poor adhesive\nThe tape did not hold."
        in corpus_df["document"].tolist()
    )

    with pytest.raises(ValueError, match="Corpus size"):

        build_corpus(
            reviews,
            priority_products,
            max_documents=1,
        )

