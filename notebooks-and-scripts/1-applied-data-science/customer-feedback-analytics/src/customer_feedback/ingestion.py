from pyspark.sql import functions as F


def ingest_jsonl(spark, file_path, schema):
    """
    Read and parse a JSONL source file.

    Inputs:
        spark (SparkSession): Active Spark session.
        file_path (Path): Source file path.
        schema (StructType): Source data schema.

    Outputs:
        df (DataFrame): Parsed records with ingestion metadata.
    """

    json_options = {
        "mode": "PERMISSIVE",
        "columnNameOfCorruptRecord": "_corrupt_record",
    }

    df = spark.read.text(file_path.as_uri())

    df = df.withColumnRenamed("value", "raw_json")

    df = df.withColumn(
        "record",
        F.from_json("raw_json", schema, json_options),
    )

    df = df.select(
        "record.*",
        "raw_json",
        F.lit(file_path.name).alias("source_file"),
        F.current_timestamp().alias("ingested_at"),
        (
            F.col("record").isNull()
            | F.col("record._corrupt_record").isNotNull()
        ).alias("parse_error"),
    )

    return df