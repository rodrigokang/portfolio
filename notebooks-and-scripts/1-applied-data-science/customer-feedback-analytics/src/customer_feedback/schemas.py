from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    LongType,
    BooleanType,
    ArrayType,
)


# Customer reviews

review_image_schema = StructType([
    StructField("small_image_url", StringType()),
    StructField("medium_image_url", StringType()),
    StructField("large_image_url", StringType()),
    StructField("attachment_type", StringType()),
])

reviews_schema = StructType([
    StructField("rating", DoubleType()),
    StructField("title", StringType()),
    StructField("text", StringType()),
    StructField("images", ArrayType(review_image_schema)),
    StructField("asin", StringType()),
    StructField("parent_asin", StringType()),
    StructField("user_id", StringType()),
    StructField("timestamp", LongType()),
    StructField("helpful_vote", LongType()),
    StructField("verified_purchase", BooleanType()),
    StructField("_corrupt_record", StringType()),
])


# Product metadata

product_image_schema = StructType([
    StructField("thumb", StringType()),
    StructField("large", StringType()),
    StructField("variant", StringType()),
    StructField("hi_res", StringType()),
])

metadata_schema = StructType([
    StructField("main_category", StringType()),
    StructField("title", StringType()),
    StructField("average_rating", DoubleType()),
    StructField("rating_number", LongType()),
    StructField("features", ArrayType(StringType())),
    StructField("description", ArrayType(StringType())),
    StructField("price", StringType()),
    StructField("images", ArrayType(product_image_schema)),
    StructField("videos", StringType()),
    StructField("store", StringType()),
    StructField("categories", ArrayType(StringType())),
    StructField("details", StringType()),
    StructField("parent_asin", StringType()),
    StructField("bought_together", StringType()),
    StructField("_corrupt_record", StringType()),
])