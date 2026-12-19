# Customer Feedback Analytics — Notebooks

Which products warrant investigation, and what do customers say went wrong? These six notebooks trace the analysis from raw Amazon reviews to an early version of the feedback assistant. Each includes saved outputs, so you can follow the analysis without running the code.

For a shorter route through the findings, start with [Gold Layer](gold-layer.ipynb) and continue through the two notebooks on retrieval and generation.

## Reading order

| Notebook | Question investigated |
|---|---|
| [Source Data Exploration](source-data-exploration.ipynb) | Which fields link reviews to products, and how should Spark read nested records? |
| [Bronze Layer](bronze-layer.ipynb) | Did every source record reach the Delta tables, and which records failed to parse? |
| [Silver Layer](silver-layer.ipynb) | When records share a review key but disagree on content, which version should count? |
| [Gold Layer](gold-layer.ipynb) | Which products have a high share of low ratings, and how does that share vary with monthly review volume? |
| [Semantic Retrieval](semantic-retrieval.ipynb) | Can a search within one product find reviews that address a specific concern? |
| [Retrieval-Augmented Generation](retrieval-augmented-generation.ipynb) | How accurately does a locally hosted language model summarise the reviews it cites? |

## From ratings to evidence

Among products with at least 1,000 reviews, hair extension tape (`B0967V2TSG`) had the highest share of one- and two-star ratings. Customers gave it 813 low ratings out of 1,074 reviews (75.70%). Some reviewers described extensions coming loose after washing. Another reviewer reported that the tape held.

The 75.70% figure includes all low ratings, whatever the reason. To estimate how often customers reported adhesion failures, an analyst would need to define the issue and apply that definition consistently across the product’s reviews.

## What changed in the assistant

In the semantic retrieval experiment, 24 of the 25 passages returned for five questions were judged relevant. That gives a mean Precision@5 of 0.96 on this small set. A passage can address the right topic and still be misinterpreted in a summary.

The final notebook illustrates this risk. Qwen2.5-7B generated free-form answers with review references. In one case, the answer misinterpreted a comparison between adhesive tapes even though the cited review existed.

The [current assistant](../src/customer_feedback/rag.py) asks the model to select sentence identifiers. Python checks the identifiers and displays the corresponding excerpts alongside their sources. The assistant can also flag a question about another product or decline to answer when evidence is insufficient.

This makes the wording easy to verify. Relevance still needs review. In a separate [five-question diagnostic](../scripts/check_rag.py), the assistant returned the expected decision in all five cases, but both answers containing excerpts included a weak or irrelevant selection. One was a recommendation shown in response to a question about complaints.

## Before running the notebooks

For the current pipeline and application, follow the [deployment guide](../DEPLOYMENT.md). The [dataset guide](../DATASET.md) describes the source files and validation checks.

**Running the notebooks can replace existing data.** Bronze, Silver and Gold overwrite their respective Delta tables. Semantic Retrieval writes the embeddings, passages and manifest to the configured index directory. To reproduce the experiments independently, set `CUSTOMER_FEEDBACK_DATA_DIR` to a separate directory containing the original files under `raw/` before starting the kernel.

Check the Spark settings in Source Data Exploration before running it. The final notebook expects Ollama at `http://localhost:11434` with `qwen2.5:7b` installed. The application’s language model can be configured separately.
