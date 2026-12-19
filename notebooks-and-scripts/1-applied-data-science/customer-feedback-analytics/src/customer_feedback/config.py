import os

from pathlib import Path


# Data paths
data_dir = Path(os.environ["CUSTOMER_FEEDBACK_DATA_DIR"])

raw_dir = data_dir / "raw"
bronze_dir = data_dir / "interim" / "bronze"
silver_dir = data_dir / "interim" / "silver"
gold_dir = data_dir / "processed" / "gold"
semantic_dir = data_dir / "processed" / "semantic"
serving_dir = data_dir / "processed" / "serving"

reviews_path = raw_dir / "Beauty_and_Personal_Care.jsonl"
metadata_path = raw_dir / "meta_Beauty_and_Personal_Care.jsonl"

bronze_reviews_path = bronze_dir / "bronze_reviews"
bronze_metadata_path = bronze_dir / "bronze_metadata"

silver_reviews_path = silver_dir / "silver_reviews"
silver_products_path = silver_dir / "silver_products"

gold_product_metrics_path = gold_dir / "product_metrics"
gold_product_monthly_metrics_path = gold_dir / "product_monthly_metrics"


# Spark configuration
spark_master = os.environ.get(
    "SPARK_MASTER",
    "local[8]",
)

driver_memory = os.environ.get(
    "SPARK_DRIVER_MEMORY",
    "12g",
)

shuffle_partitions = int(
    os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64")
)

# Semantic indexing configuration
min_reviews = 1000
max_products = 10
max_documents = 25_000

embedding_model_name = "sentence-transformers/all-MiniLM-L6-v2"

chunk_size = 224
chunk_overlap = 32
embedding_batch_size = 64

# RAG configuration
ollama_url = os.environ.get(
    "OLLAMA_URL",
    "http://localhost:11434",
)

llm_name = os.environ.get(
    "CUSTOMER_FEEDBACK_LLM",
    "qwen2.5:7b",
)

top_k = 5

generation_options = {
    "temperature": 0.0,
    "num_ctx": 4096,
    "num_predict": 400,
}