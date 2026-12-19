"""Exercise the local RAG pipeline against the five portfolio scenarios."""

import pandas as pd

from customer_feedback import config
from customer_feedback.rag import answer_question
from customer_feedback.retrieval import load_embedding_model, load_semantic_artifacts


def main():
    products = pd.read_csv(
        config.serving_dir / "priority_products.csv", dtype={"parent_asin": str}
    )
    titles = products.set_index("parent_asin")["product_title"].to_dict()
    embeddings, chunks, manifest = load_semantic_artifacts(config.semantic_dir)
    model = load_embedding_model(manifest)
    tape, rollers = "B0967V2TSG", "B071VDGFGG"
    question = (
        "Do customers report problems with the tape failing "
        "to hold hair extensions in place?"
    )
    cases = [
        (tape, question, "supported"),
        (tape, "What are the main complaints about this product?", "supported"),
        (rollers, question, "product_mismatch"),
        (tape, "What are the exact manufacturing batch numbers associated "
         "with the adhesive failures?", "insufficient_evidence"),
        (rollers, "How long does the battery last?", "insufficient_relevance"),
    ]
    # Human-labelled examples for this fixed dataset. These checks belong
    # only in evaluation. New valid excerpts require manual review.
    references = [
        ("first wash", "extensions came out", "extensions starting falling out",
         "tape, fell out", "extensions fell out", "keeps the tape in extensions",
         "fall out right away", "adhesive isn't that sticky"),
        ("get the tabs off", "extensions literally fall out"),
        (), (), (),
    ]
    failures = 0
    review_flags = 0
    for (asin, query, expected), reference in zip(cases, references, strict=True):
        print("<>" * 36)
        print(asin, query, flush=True)
        result = answer_question(
            query=query, parent_asin=asin, product_title=titles[asin],
            product_titles=list(titles.values()), model=model,
            embeddings=embeddings, chunks_df=chunks,
            ollama_url=config.ollama_url, llm_name=config.llm_name,
            options=config.generation_options, top_k=config.top_k,
        )
        print(result["answer"])
        for field in ("status", "completion_reason", "validation_error",
                      "cited_sources", "retrieval_time", "generation_time"):
            print(f"{field}: {result[field]}")
        print("Expected:", expected)
        for row in result["evidence"].itertuples():
            print(f"[{row.source_id}] {row.similarity:.3f} {row.chunk_text}")
        if reference and result["status"] == "supported":
            excerpts = result["excerpts"]
            unmatched = [source for source, text in excerpts
                         if not any(x in text.lower() for x in reference)]
            if unmatched or not excerpts:
                print("Manual review required for excerpts:", unmatched)
                review_flags += 1
        if result["status"] != expected:
            failures += 1
    print(f"Unexpected statuses: {failures}/{len(cases)}")
    print(f"Cases with unrecognised excerpts: {review_flags}")
    print("Check relevance and context manually for each excerpt.")
    raise SystemExit(int(failures + review_flags > 0))


if __name__ == "__main__":
    main()

