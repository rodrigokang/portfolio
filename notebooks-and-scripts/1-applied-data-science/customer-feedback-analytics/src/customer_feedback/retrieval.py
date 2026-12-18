import json

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


def load_semantic_artifacts(semantic_dir):
    """
    Load and validate the persisted semantic retrieval artifacts.

    Inputs:
        semantic_dir (Path): Directory containing the artifacts.

    Outputs:
        embeddings (ndarray): Normalised document embeddings.
        chunks_df (DataFrame): Document segments and metadata.
        manifest (dict): Model and corpus configuration.
    """

    with (semantic_dir / "manifest.json").open(
        "r", encoding="utf-8"
    ) as file:
        manifest = json.load(file)

    with np.load(
        semantic_dir / "embeddings.npz",
        allow_pickle=False,
    ) as archive:
        embeddings = archive["embeddings"]
        chunk_ids = archive["chunk_ids"]

    chunks_df = pd.read_json(
        semantic_dir / "chunks.jsonl",
        lines=True,
        dtype={
            "chunk_id": str,
            "review_id": str,
            "parent_asin": str,
        },
    )

    expected_shape = (
        manifest["chunk_count"],
        manifest["embedding_dimension"],
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Invalid embedding dimensions.")

    if str(embeddings.dtype) != manifest["embedding_dtype"]:
        raise ValueError("Invalid embedding data type.")

    if not np.array_equal(
        chunk_ids,
        chunks_df["chunk_id"].to_numpy(dtype=str),
    ):
        raise ValueError("Embedding and document alignment mismatch.")

    if not chunks_df["chunk_id"].is_unique:
        raise ValueError("Duplicate segment identifiers.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values.")

    if not manifest["normalised_embeddings"]:
        raise ValueError("Normalised embeddings are required.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5,
    ):
        raise ValueError("Invalid embedding norms.")

    return embeddings, chunks_df, manifest


def load_embedding_model(manifest):
    """
    Load the embedding model used during document indexing.

    Inputs:
        manifest (dict): Model and corpus configuration.

    Outputs:
        model (SentenceTransformer): Embedding model.
    """

    model = SentenceTransformer(
        manifest["model_name"],
        device="cpu",
    )

    if (
        model.get_embedding_dimension()
        != manifest["embedding_dimension"]
    ):
        raise ValueError("Embedding model dimension mismatch.")

    if model.max_seq_length != manifest["max_sequence_length"]:
        raise ValueError("Embedding model sequence length mismatch.")

    return model


def retrieve_reviews(
    query,
    parent_asin,
    model,
    embeddings,
    chunks_df,
    top_k=5,
):
    """
    Retrieve semantically relevant reviews for a selected product.

    Inputs:
        query (str): Natural language query.
        parent_asin (str): Product identifier.
        model (SentenceTransformer): Embedding model.
        embeddings (ndarray): Normalised document embeddings.
        chunks_df (DataFrame): Document segments and metadata.
        top_k (int): Maximum number of returned reviews.

    Outputs:
        results (DataFrame): Ranked reviews with similarity scores.
    """

    if not query.strip() or top_k < 1:
        raise ValueError("Invalid query or top_k.")

    candidate_indices = np.flatnonzero(
        chunks_df["parent_asin"].to_numpy() == parent_asin
    )

    if len(candidate_indices) == 0:
        raise ValueError("No indexed reviews for the selected product.")

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    scores = embeddings[candidate_indices] @ query_embedding

    ranked_indices = np.argsort(-scores, kind="stable")

    results = chunks_df.iloc[
        candidate_indices[ranked_indices]
    ].copy()

    results["similarity"] = scores[ranked_indices]

    results = (
        results.drop_duplicates("review_id")
        .head(top_k)
        .reset_index(drop=True)
    )

    return results