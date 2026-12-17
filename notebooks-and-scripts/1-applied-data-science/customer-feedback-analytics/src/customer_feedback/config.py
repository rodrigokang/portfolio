import os

from pathlib import Path


# Data paths

data_dir = Path(os.environ["CUSTOMER_FEEDBACK_DATA_DIR"])

raw_dir = data_dir / "raw"
bronze_dir = data_dir / "interim" / "bronze"
silver_dir = data_dir / "interim" / "silver"
gold_dir = data_dir / "processed" / "gold"

reviews_path = raw_dir / "Beauty_and_Personal_Care.jsonl"
metadata_path = raw_dir / "meta_Beauty_and_Personal_Care.jsonl"

bronze_reviews_path = bronze_dir / "bronze_reviews"
bronze_metadata_path = bronze_dir / "bronze_metadata"

silver_reviews_path = silver_dir / "silver_reviews"
silver_products_path = silver_dir / "silver_products"

gold_product_metrics_path = gold_dir / "product_metrics"
gold_product_monthly_metrics_path = gold_dir / "product_monthly_metrics"


# Spark configuration

spark_master = "local[8]"
driver_memory = "12g"
shuffle_partitions = 64