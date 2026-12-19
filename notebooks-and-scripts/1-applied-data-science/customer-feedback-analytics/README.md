# Customer Feedback Analytics

Which products warrant investigation, and what do customers say went wrong? This project uses ratings to prioritise products and review excerpts to investigate specific issues in Amazon’s Beauty and Personal Care category.

## An example from the dashboard

Across 23,668,864 reviews of 1,028,731 products, **17.19%** of ratings were one or two stars. Among products with at least 1,000 reviews, hair extension tape (`B0967V2TSG`) had the highest share of low ratings. **813 of its 1,074 reviews (75.70%)** gave it one or two stars.

A search for problems with adhesion returned accounts of extensions coming loose after washing. A different reviewer said the tape held. For a product team, this suggests a specific question to investigate further. How often do customers report loss of adhesion after washing, and under what conditions?

The 75.70% figure covers **all low ratings** for this product. Estimating the frequency of an adhesion complaint would require classifying reviews against a consistent definition and checking the classification.

## Explore the results

| View | What you can investigate |
|---|---|
| **Overview** | Compare the category’s rating distribution with the ten products ranked highest by share of low ratings. |
| **Product Analysis** | Check monthly review volume alongside the low-rating share. A month with one negative review can reach 100%. |
| **Feedback Assistant** | Ask a question about an indexed product, then inspect each excerpt alongside the retrieved passage, rating and review date. |

## How the application works

**Batch processing.** PySpark reads the two JSONL files and writes Delta Lake tables locally. Bronze retains the source records and parsing results. Silver deduplicates reviews and links them to products. Gold aggregates ratings by product and month. A separate export supplies the dashboard with category totals and the ten priority products.

**Retrieval and inference.** The semantic index covers 18,349 reviews from those ten products. MiniLM embeds the question and retrieves passages from up to five distinct reviews for the selected product. The application ranks candidate sentences and asks Qwen, served locally by Ollama, to select identifiers. Python validates the selection and displays the corresponding text. Readers can inspect the original context under **Retrieved evidence**.

**Deployment.** Docker Compose runs Streamlit and Ollama. The app reads the analytical export and semantic index from two read-only mounts. Spark runs during data preparation, so dashboard queries do not start Spark or scan the raw files.

## What the checks established

The local run passed 37 automated tests. A separate five-question diagnostic covered a specific issue, general complaints, a different product, missing batch numbers and an unrelated question. All five returned the expected decision. Two answers also included a weak or irrelevant excerpt, including a recommendation in response to a question about complaints.

These examples were used during development. They illustrate the difference between reproducing source text accurately and selecting relevant evidence. Performance on new questions and products remains unmeasured.

## Run the project

- **Starting from the original reviews?** Follow the [deployment guide](DEPLOYMENT.md#1-configure-the-shell) and use the [dataset guide](DATASET.md) for downloads, field definitions and processing checks.
- **Already have the six prepared files?** Set the [shell variables](DEPLOYMENT.md#1-configure-the-shell) and go directly to [Docker Compose](DEPLOYMENT.md#3-start-the-application).

The repository contains the [notebooks](notebooks/), [Python package](src/customer_feedback/), [pipeline and diagnostic scripts](scripts/), [Streamlit app](app/) and [tests](tests/). Data and model weights are stored separately.

## Reproduce the portfolio figures

From the project directory, activate the Python environment and set `CUSTOMER_FEEDBACK_DATA_DIR` to the directory containing `processed/serving/`. The script reads `priority_products.csv` and `priority_product_monthly_metrics.csv` from the same serving export. See the [deployment guide](DEPLOYMENT.md) to prepare these files from scratch.

```bash
python -m pip install -e ".[figures]"
python scripts/generate_figures.py
```

The script uses the exported counts to rank products and plot the last twelve observed months for hair extension tape (`B0967V2TSG`). It writes `product-prioritisation.png` and `monthly-customer-feedback.png` to `output/figures/`. Once the CSV files are available, the figures can be regenerated without Spark or Docker.
