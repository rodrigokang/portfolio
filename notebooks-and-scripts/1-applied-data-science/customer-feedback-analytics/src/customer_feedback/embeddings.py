import json

import numpy as np
import pandas as pd

from pyspark.sql import functions as F


def build_corpus(reviews, priority_products, max_documents=25_000):
    """
    Construct the document corpus for the selected products.

    Inputs:
        reviews (DataFrame): Silver customer reviews.
        priority_products (DataFrame): Selected priority products.
        max_documents (int): Maximum number of local documents.

    Outputs:
        corpus_df (DataFrame): Local document corpus.
    """

    if max_documents < 1:
        raise ValueError("Invalid corpus size limit.")

    corpus = (
        reviews.join(
            F.broadcast(
                priority_products.select(
                    "parent_asin",
                    "product_title",
                )
            ),
            on="parent_asin",
            how="inner",
        )
        .filter(F.col("text").isNotNull())
        .select(
            "review_id",
            "parent_asin",
            "product_title",
            "rating",
            "review_timestamp",
            "title",
            "text",
            "helpful_vote",
            "verified_purchase",
        )
        .withColumn(
            "document",
            F.concat_ws("\n", "title", "text"),
        )
    )

    corpus_df = (
        corpus.orderBy("parent_asin", "review_id")
        .limit(max_documents + 1)
        .toPandas()
    )

    if not 0 < len(corpus_df) <= max_documents:
        raise ValueError("Corpus size outside the permitted range.")

    if not corpus_df["review_id"].is_unique:
        raise ValueError("Duplicate review identifiers.")

    return corpus_df


def segment_documents(
    corpus_df,
    model,
    chunk_size=224,
    chunk_overlap=32,
):
    """
    Segment documents exceeding the model's token limit.

    Inputs:
        corpus_df (DataFrame): Local document corpus.
        model (SentenceTransformer): Embedding model.
        chunk_size (int): Maximum content tokens per segment.
        chunk_overlap (int): Number of overlapping tokens.

    Outputs:
        chunks_df (DataFrame): Document segments and metadata.
    """

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid segmentation parameters.")

    special_tokens = model.tokenizer.num_special_tokens_to_add()

    if chunk_size + special_tokens > model.max_seq_length:
        raise ValueError("Segment size exceeds the model's token limit.")

    tokenised_documents = model.tokenizer(
        corpus_df["document"].tolist(),
        add_special_tokens=True,
        padding=False,
        truncation=False,
    )

    token_lengths = [
        len(tokens)
        for tokens in tokenised_documents["input_ids"]
    ]

    chunks = []

    for review, token_count in zip(
        corpus_df.itertuples(index=False),
        token_lengths,
    ):

        if token_count <= model.max_seq_length:
            text_chunks = [review.document]

        else:
            encoding = model.tokenizer(
                review.document,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
            )

            offsets = encoding["offset_mapping"]
            text_chunks = []

            for start in range(
                0, len(offsets), chunk_size - chunk_overlap
            ):

                end = min(start + chunk_size, len(offsets))

                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]

                text_chunks.append(
                    review.document[char_start:char_end]
                )

                if end == len(offsets):
                    break

        for chunk_index, chunk_text in enumerate(text_chunks):

            chunks.append({
                "chunk_id": f"{review.review_id}:{chunk_index}",
                "review_id": review.review_id,
                "parent_asin": review.parent_asin,
                "rating": review.rating,
                "review_timestamp": review.review_timestamp,
                "chunk_text": chunk_text,
            })

    chunks_df = pd.DataFrame(chunks)

    if chunks_df.empty:
        raise ValueError("No document segments generated.")

    if not chunks_df["chunk_id"].is_unique:
        raise ValueError("Duplicate segment identifiers.")

    if chunks_df["review_id"].nunique() != len(corpus_df):
        raise ValueError("Incomplete document segmentation.")

    tokenised_chunks = model.tokenizer(
        chunks_df["chunk_text"].tolist(),
        add_special_tokens=True,
        padding=False,
        truncation=False,
    )

    max_token_length = max(
        len(tokens)
        for tokens in tokenised_chunks["input_ids"]
    )

    if max_token_length > model.max_seq_length:
        raise ValueError("Segment exceeds the model's token limit.")

    return chunks_df


def generate_embeddings(chunks_df, model, batch_size=64):
    """
    Generate normalised embeddings for document segments.

    Inputs:
        chunks_df (DataFrame): Document segments.
        model (SentenceTransformer): Embedding model.
        batch_size (int): Number of segments processed per batch.

    Outputs:
        embeddings (ndarray): Normalised document embeddings.
    """

    embeddings = model.encode(
        chunks_df["chunk_text"].tolist(),
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    expected_shape = (
        len(chunks_df),
        model.get_embedding_dimension(),
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Invalid embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError("Invalid embedding norms.")

    return embeddings


def save_semantic_artifacts(
    semantic_dir,
    embeddings,
    chunks_df,
    model,
    model_name,
    chunk_size,
    chunk_overlap,
    min_reviews,
    max_products,
):
    """
    Persist embeddings, document segments and model configuration.

    Inputs:
        semantic_dir (Path): Destination directory.
        embeddings (ndarray): Normalised document embeddings.
        chunks_df (DataFrame): Document segments and metadata.
        model (SentenceTransformer): Embedding model.
        model_name (str): Embedding model identifier.
        chunk_size (int): Maximum content tokens per segment.
        chunk_overlap (int): Number of overlapping tokens.
        min_reviews (int): Minimum review count for product selection.
        max_products (int): Maximum number of selected products.

    Outputs:
        manifest (dict): Persisted model and corpus configuration.
    """

    semantic_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "model_name": model_name,
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_dtype": str(embeddings.dtype),
        "normalised_embeddings": True,
        "max_sequence_length": model.max_seq_length,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "review_count": int(chunks_df["review_id"].nunique()),
        "chunk_count": len(chunks_df),
        "product_count": int(chunks_df["parent_asin"].nunique()),
        "product_ids": sorted(
            chunks_df["parent_asin"].unique().tolist()
        ),
        "selection": {
            "min_reviews": min_reviews,
            "max_products": max_products,
        },
    }

    np.savez(
        semantic_dir / "embeddings.npz",
        embeddings=embeddings,
        chunk_ids=chunks_df["chunk_id"].to_numpy(dtype=str),
    )

    chunks_df.to_json(
        semantic_dir / "chunks.jsonl",
        orient="records",
        lines=True,
        date_format="iso",
        force_ascii=False,
    )

    with (semantic_dir / "manifest.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=4)

    return manifest