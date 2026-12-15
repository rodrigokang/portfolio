import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip

# Ensure that Spark uses the active Python environment.
os.environ["PYSPARK_PYTHON"] = sys.executable

# Define the test table location.
data_dir = Path(os.environ["CUSTOMER_FEEDBACK_DATA_DIR"])
delta_path = data_dir / "interim" / "delta_test"

# Configure Spark with Delta Lake support.
builder = (
    SparkSession.builder
    .appName("Customer Feedback - Delta Validation")
    .master("local[2]")
    .config(
        "spark.sql.extensions",
        "io.delta.sql.DeltaSparkSessionExtension"
    )
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog"
    )
)

spark = configure_spark_with_delta_pip(builder).getOrCreate()

try:
    # Create a synthetic DataFrame.
    df = spark.range(5)

    # Write the DataFrame in Delta format.
    df.write.format("delta").mode("overwrite").save(
        delta_path.as_uri()
    )

    print("Delta table written successfully.")

    # Read the Delta table.
    result = spark.read.format("delta").load(
        delta_path.as_uri()
    )

    result.show()

    # Validate the stored data.
    assert result.count() == 5
    assert (delta_path / "_delta_log").is_dir()

    print("Delta Lake validation completed successfully.")

finally:
    spark.stop()