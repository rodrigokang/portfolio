# Dataset

This project uses the **Amazon Reviews 2023** dataset, focusing on the **Beauty and Personal Care** product category. Both customer reviews and product metadata are used to support customer feedback analysis, semantic retrieval, and generative AI applications.

## Data Source

The dataset was collected by McAuley Lab at the University of California, San Diego, and contains approximately 571.54 million reviews across 33 product categories.

- [Official dataset website](https://amazon-reviews-2023.github.io/)
- [Hugging Face repository](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- [Research paper](https://arxiv.org/abs/2403.03952)

### Reference

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. arXiv:2403.03952.

## Selected Category

The project uses the `Beauty_and_Personal_Care` category, which provides sufficient data volume for investigating distributed data processing alongside machine learning and information retrieval methods.

The following statistics are reported by the dataset authors.

| Metric | Approximate value |
|---|---:|
| Reviews | 23.9 million |
| Users | 11.3 million |
| Products represented in reviews | 1.0 million |
| Review tokens | 1.1 billion |
| Metadata tokens | 913.7 million |

## Raw Data Files

| File | Description |
|---|---|
| `Beauty_and_Personal_Care.jsonl` | Customer reviews, ratings, timestamps, and review attributes. |
| `meta_Beauty_and_Personal_Care.jsonl` | Product identifiers, descriptions, categories, and additional product attributes. |

Both files are available in the official Hugging Face repository:

- [Customer reviews](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Beauty_and_Personal_Care.jsonl)
- [Product metadata](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/meta_categories/meta_Beauty_and_Personal_Care.jsonl)

The files must be placed in the `data/raw/` directory before running the data processing pipeline.

## Data Dictionary

### Customer Reviews

| Field | Description |
|---|---|
| `rating` | Customer rating on a scale from 1 to 5. |
| `title` | Review title. |
| `text` | Review content. |
| `images` | Images attached to the review. |
| `asin` | Product variant identifier. |
| `parent_asin` | Parent product identifier. |
| `user_id` | Reviewer identifier. |
| `timestamp` | Review submission timestamp. |
| `helpful_vote` | Number of helpful votes. |
| `verified_purchase` | Purchase verification indicator. |

### Product Metadata

| Field | Description |
|---|---|
| `main_category` | Main product category. |
| `title` | Product name. |
| `average_rating` | Rating reported in the product metadata. |
| `rating_number` | Number of ratings reported in the metadata. |
| `features` | Product features. |
| `description` | Product description. |
| `price` | Reported product price. |
| `images` | Product images. |
| `videos` | Product videos. |
| `store` | Store associated with the product. |
| `categories` | Product category hierarchy. |
| `details` | Additional product attributes. |
| `parent_asin` | Parent product identifier. |
| `bought_together` | Associated products, where available. |

## Data Integration

Customer reviews and product metadata are linked through the `parent_asin` field.

The expected relationship is many-to-one, with multiple reviews associated with a single parent product. Key uniqueness, missing identifiers, and metadata coverage will be assessed before integrating the datasets.

## Data Organisation

- `data/raw/`: Original source files.
- `data/interim/`: Intermediate datasets generated during processing.
- `data/processed/`: Validated datasets prepared for downstream analysis and modelling.

Raw data files remain unchanged throughout the project.

## Processing Strategy

The project adopts an incremental processing strategy. Smaller subsets are used during development and testing, while larger datasets are used to evaluate distributed processing and scalability.

The volume of data used for machine learning, embedding generation, and semantic retrieval is determined independently according to the analytical objectives and computational requirements of each stage.

Data processing is implemented using PySpark, with distributed execution and persistent analytical tables managed through Databricks and Delta Lake.

## Data Quality and Limitations

The initial data validation stage will examine:

- Schema consistency.
- Missing values.
- Duplicate records.
- Product identifier integrity.
- Metadata coverage.
- Rating distributions.
- Review language.
- Temporal coverage.

Customer ratings are treated as indicators of reported satisfaction rather than independently annotated sentiment labels.

The dataset is historical and does not necessarily represent current product information or the broader customer population.

## Reproducibility

The raw datasets are not included in the project repository due to their size. Users should obtain the files directly from the original data provider.

Processing parameters, sampling procedures, and generated datasets will be documented throughout the implementation.