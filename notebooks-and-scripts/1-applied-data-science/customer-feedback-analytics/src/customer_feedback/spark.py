import os
import sys

from pathlib import Path
from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip

from customer_feedback.config import (
    spark_master,
    driver_memory,
    shuffle_partitions,
)


def create_spark_session(app_name):
    """
    Initialise a local Spark session with Delta Lake support.

    Inputs:
        app_name (str): Spark application name.

    Outputs:
        spark (SparkSession): Configured Spark session.
    """

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_SUBMIT_ARGS"] = (
        f"--driver-memory {driver_memory} pyspark-shell"
    )

    local_dir = Path.home() / "spark-local"
    local_dir.mkdir(parents=True, exist_ok=True)

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(spark_master)
        .config("spark.local.dir", str(local_dir))
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
    )

    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    return spark