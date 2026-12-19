# Amazon Reviews 2023 · Beauty and Personal Care

The project uses the raw **Beauty_and_Personal_Care** category from [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), collected by McAuley Lab at UC San Diego. The release includes historical reviews. The year in its name does not restrict the analysis to reviews written in 2023.

The [project overview](README.md) describes the analysis. The [deployment guide](DEPLOYMENT.md) covers environment setup, processing and serving.

## Download the source files

Use Bash with `wget` and `gzip`. Set `CUSTOMER_FEEDBACK_DATA_DIR` to an absolute path outside the repository. The default below matches the tested WSL setup. Run this block in a subshell so the working directory stays unchanged.

```bash
export CUSTOMER_FEEDBACK_DATA_DIR="${CUSTOMER_FEEDBACK_DATA_DIR:-$HOME/customer-feedback-data}"
(
    set -e
    mkdir -p "$CUSTOMER_FEEDBACK_DATA_DIR/raw"
    cd "$CUSTOMER_FEEDBACK_DATA_DIR/raw"
    base="https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
    for file in review_categories/Beauty_and_Personal_Care.jsonl \
                meta_categories/meta_Beauty_and_Personal_Care.jsonl
    do
        name="${file##*/}"
        if [ ! -e "$name" ]; then
            wget -c "$base/$file.gz"
            gzip -t "$name.gz"
            gunzip "$name.gz"
        fi
        stat -c '%n %s bytes' "$name"
    done
)
```

The block resumes partial downloads and skips existing uncompressed files. Compare the printed sizes with the observed values before processing. A size match alone cannot establish file identity.

| Uncompressed file | Bytes in the tested copy | Records read |
|---|---:|---:|
| `Beauty_and_Personal_Care.jsonl` | 11,021,458,876 | 23,911,390 |
| `meta_Beauty_and_Personal_Care.jsonl` | 2,835,194,976 | 1,028,914 |

Use the raw category files. Filtered subsets and train/test splits have different populations. The [Hugging Face catalogue](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) provides an alternative source.

## Data dictionary

### Customer reviews

| Field | Description |
|---|---|
| `rating` | Customer rating on a scale from 1 to 5. |
| `title` | Review title. |
| `text` | Review content. |
| `images` | Images attached to the review. |
| `asin` | Product variant identifier. |
| `parent_asin` | Parent product identifier. |
| `user_id` | Reviewer identifier. |
| `timestamp` | Review submission time. Monthly aggregates use UTC. |
| `helpful_vote` | Number of helpful votes. |
| `verified_purchase` | Purchase verification indicator. |

### Product metadata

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

## From raw records to analytical measures

Reviews link to product metadata through `parent_asin`. Multiple variants can belong to one parent, so an issue reported for one variant may not apply to every variant. The dashboard calculates ratings from the retained reviews. The metadata fields `average_rating` and `rating_number` describe the catalogue and can differ from those calculations.

| Check | Observed result |
|---|---:|
| Parsing errors across both files | 0 |
| Unique reviews after Silver processing | 23,668,864 |
| Difference between raw and retained review counts | 242,526 |
| Unique parent products in Silver | 1,028,914 |
| Retained reviews without matching metadata | 0 |
| Parent products with reviews in Gold | 1,028,731 |
| Product-month rows in Gold | 7,524,072 |
| Product-month rows exported for the ten priority products | 625 |

The 183-product difference reflects the distinction between the metadata catalogue and products represented in the review aggregates. The category average weights each retained review equally. Low ratings are 1–2 stars, middle ratings 3 stars and high ratings 4–5 stars. For example, 4,069,725 low ratings divided by 23,668,864 retained reviews gives 17.19%.

## Storage and scope

Paths are relative to `CUSTOMER_FEEDBACK_DATA_DIR`.

| Path | Contents |
|---|---|
| `raw/` | Two uncompressed JSONL inputs |
| `interim/bronze/` | Parsed fields, source JSON and ingestion metadata |
| `interim/silver/` | Cleaned reviews and products |
| `processed/gold/` | Product and monthly Delta tables |
| `processed/serving/` | Dashboard summary and priority product CSV files |
| `processed/semantic/` | 18,538 segments, 384-dimensional embeddings and the index manifest |

Reviewers are self-selected. Ratings measure reported satisfaction and have no independent sentiment annotation. The priority list favours products with a high share of low ratings among those with at least 1,000 reviews. The assistant searches only those ten products. Its retrieved excerpts cannot establish prevalence, causality or current product quality.

## Reference

Y. Hou, J. Li, Z. He, A. Yan, X. Chen and J. McAuley, “[Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952),” 2024.
