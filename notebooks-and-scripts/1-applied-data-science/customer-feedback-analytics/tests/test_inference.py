from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from customer_feedback.embeddings import save_semantic_artifacts

from customer_feedback.retrieval import (
    load_semantic_artifacts,
    retrieve_reviews,
)

from customer_feedback.rag import (
    validate_citations,
    answer_question,
)


@pytest.fixture
def semantic_data():
    """
    Provide a small synthetic semantic retrieval dataset.
    """

    chunks_df = pd.DataFrame({
        "chunk_id": ["r1:0", "r1:1", "r2:0", "r3:0"],
        "review_id": ["r1", "r1", "r2", "r3"],
        "parent_asin": ["A", "A", "A", "B"],
        "rating": [1, 1, 5, 1],
        "chunk_text": [
            "Poor adhesive.",
            "The tape did not hold.",
            "The tape worked well.",
            "The product broke.",
        ],
    })

    embeddings = np.array(
        [
            [0.6, 0.8],
            [1.0, 0.0],
            [0.8, 0.6],
            [1.0, 0.0],
        ],
        dtype=np.float32,
    )

    model = SimpleNamespace(
        encode=lambda *args, **kwargs: np.array(
            [1.0, 0.0],
            dtype=np.float32,
        ),
        max_seq_length=256,
    )

    return embeddings, chunks_df, model


@pytest.fixture
def artifact_dir(tmp_path, semantic_data):
    """
    Persist synthetic artifacts in a temporary directory.
    """

    embeddings, chunks_df, model = semantic_data

    save_semantic_artifacts(
        semantic_dir=tmp_path,
        embeddings=embeddings,
        chunks_df=chunks_df,
        model=model,
        model_name="test-model",
        chunk_size=224,
        chunk_overlap=32,
        min_reviews=1,
        max_products=2,
    )

    return tmp_path


def test_retrieve_reviews(semantic_data):

    embeddings, chunks_df, model = semantic_data

    results = retrieve_reviews(
        query="Does the tape hold?",
        parent_asin="A",
        model=model,
        embeddings=embeddings,
        chunks_df=chunks_df,
        top_k=2,
    )

    assert results["parent_asin"].eq("A").all()
    assert results["review_id"].is_unique
    assert results["chunk_id"].tolist() == ["r1:1", "r2:0"]

    np.testing.assert_allclose(
        results["similarity"],
        [1.0, 0.8],
    )


@pytest.mark.parametrize(
    "query, parent_asin, top_k",
    [
        ("", "A", 2),
        ("Does the tape hold?", "A", 0),
        ("Does the tape hold?", "C", 2),
    ],
)
def test_invalid_retrieval(
    semantic_data,
    query,
    parent_asin,
    top_k,
):

    embeddings, chunks_df, model = semantic_data

    with pytest.raises(ValueError):

        retrieve_reviews(
            query=query,
            parent_asin=parent_asin,
            model=model,
            embeddings=embeddings,
            chunks_df=chunks_df,
            top_k=top_k,
        )


def test_artifact_persistence(artifact_dir, semantic_data):

    embeddings, chunks_df, _ = semantic_data

    stored_embeddings, stored_chunks, manifest = (
        load_semantic_artifacts(artifact_dir)
    )

    np.testing.assert_array_equal(
        stored_embeddings,
        embeddings,
    )

    pd.testing.assert_frame_equal(
        stored_chunks,
        chunks_df,
    )

    assert manifest["chunk_count"] == 4
    assert manifest["review_count"] == 3
    assert manifest["product_count"] == 2
    assert manifest["embedding_dimension"] == 2


def test_invalid_artifact_alignment(artifact_dir):

    chunks_path = artifact_dir / "chunks.jsonl"

    chunks_df = pd.read_json(
        chunks_path,
        lines=True,
    )

    chunks_df.iloc[::-1].to_json(
        chunks_path,
        orient="records",
        lines=True,
    )

    with pytest.raises(ValueError, match="alignment"):

        load_semantic_artifacts(artifact_dir)


def test_validate_citations():

    evidence = pd.DataFrame({
        "source_id": ["R1", "R2"],
    })

    answer = "Different experiences were reported [R1, R2, R9]."

    cited_sources, invalid_sources = validate_citations(
        answer,
        evidence,
    )

    assert cited_sources == ["R1", "R2", "R9"]
    assert invalid_sources == ["R9"]


def test_response_without_citations():

    evidence = pd.DataFrame({
        "source_id": ["R1", "R2"],
    })

    cited_sources, invalid_sources = validate_citations(
        "The supplied evidence is insufficient.",
        evidence,
    )

    assert cited_sources == []
    assert invalid_sources == []


def test_answer_question(semantic_data, monkeypatch):

    embeddings, chunks_df, model = semantic_data

    response = Mock()

    response.json.return_value = {
        "message": {
            "content": (
                "Customers reported adhesive failures [R1], "
                "although a favourable experience was also reported [R2]."
            ),
        },
        "prompt_eval_count": 100,
        "eval_count": 20,
        "done_reason": "stop",
    }

    post = Mock(return_value=response)

    monkeypatch.setattr(
        "customer_feedback.rag.requests.post",
        post,
    )

    result = answer_question(
        query="Does the tape hold?",
        parent_asin="A",
        model=model,
        embeddings=embeddings,
        chunks_df=chunks_df,
        ollama_url="http://localhost:11434",
        llm_name="test-model",
        options={"temperature": 0.0},
        top_k=2,
        product_title="Hair extension tape",
    )

    assert len(result["evidence"]) == 2
    assert result["cited_sources"] == ["R1", "R2"]
    assert result["invalid_citations"] == []
    assert result["completion_reason"] == "stop"

    post.assert_called_once()

    request = post.call_args

    assert request.args[0] == "http://localhost:11434/api/chat"
    assert request.kwargs["json"]["model"] == "test-model"
    assert request.kwargs["json"]["stream"] is False

    assert (
        "Product title: Hair extension tape"
        in request.kwargs["json"]["messages"][1]["content"]
    )

    response.raise_for_status.assert_called_once()


def test_insufficient_relevance(semantic_data, monkeypatch):

    embeddings, chunks_df, model = semantic_data

    model.encode = lambda *args, **kwargs: np.array(
        [0.0, -1.0],
        dtype=np.float32,
    )

    post = Mock()

    monkeypatch.setattr(
        "customer_feedback.rag.requests.post",
        post,
    )

    result = answer_question(
        query="How long does the battery last?",
        parent_asin="A",
        model=model,
        embeddings=embeddings,
        chunks_df=chunks_df,
        ollama_url="http://localhost:11434",
        llm_name="test-model",
        options={"temperature": 0.0},
        top_k=2,
        product_title="Hair extension tape",
        min_similarity=0.40,
    )

    assert result["completion_reason"] == "insufficient_relevance"
    assert result["generation_time"] == 0.0
    assert result["cited_sources"] == []
    assert result["invalid_citations"] == []

    post.assert_not_called()

