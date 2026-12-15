import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Ensure that Spark uses the active Python environment.
os.environ["PYSPARK_PYTHON"] = sys.executable

# Create a local Spark session.
spark = (
    SparkSession.builder
    .appName("Customer Feedback - Spark Validation")
    .master("local[2]")
    .getOrCreate()
)

try:
    # Environment information.
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Spark version: {spark.version}")
    print(f"Spark master: {spark.sparkContext.master}")
    print(f"Python executable: {sys.executable}")

    # Create a synthetic DataFrame.
    df = spark.range(5)

    # Apply a transformation.
    result = df.withColumn("squared", F.col("id") ** 2)

    # Execute actions.
    result.show()
    assert result.count() == 5

    # Validate Python worker execution.
    spark.createDataFrame([(1,), (2,)], ["value"]).show()

    print("Spark validation completed successfully.")

finally:
    spark.stop()