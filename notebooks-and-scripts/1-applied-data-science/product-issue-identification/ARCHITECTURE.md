# From customer reviews to an investigation

The notebook produces two kinds of evidence. The dashboard reads topic tables for questions about past reviews. A separate HTTP service scores new text. The assistant can use both sources during an investigation.

```mermaid
flowchart TD
    N[Notebook] --> T[CSV exports]
    N --> M[Fitted pipeline and metadata]
    subgraph C[Local Docker Compose]
        S[Streamlit] --> G[LangGraph]
        S --> F[Azure Functions]
        G --> K[LangChain tools]
        K --> F
        F --> A[Azurite storage emulator]
    end
    S -->|Read only| T
    K -->|Read only| T
    F -->|Load| M
    G -->|Local HTTP| O[Ollama on Windows]
```

Arrows from the notebook indicate exports. The remaining arrows show runtime dependencies. The [Compose file](azure/docker-compose.yml) mounts only the tables into the app. The [function image](azure/Dockerfile) contains the fitted pipeline. The raw reviews stay outside both images.

## What the notebook estimates

The notebook assigns negative labels to one- and two-star reviews, neutral labels to three-star reviews and positive labels to four- and five-star reviews. A three-star review may contain both praise and criticism. The label describes the rating category and can miss those distinctions.

The primary evaluation groups reviews by `parent_asin` before splitting the data. Keeping each product on one side of the split tests how well the classifier generalises to unseen products. The evaluation fit used 34,696 reviews. After testing on 8,334 reviews of unseen products, the notebook refitted the deployment model on all 43,030 reviews covering 22,746 products. Macro F1 gives each class equal weight.

A separate notebook analysis uses non-negative matrix factorisation to explore themes in one- to three-star reviews. The terms and example reviews provide context for interpreting each topic. A topic alone cannot establish a product defect or its prevalence among buyers.

## What the service loads

The notebook writes a fitted TF–IDF vectoriser and logistic regression classifier to `artifacts/sentiment_pipeline.joblib`. The accompanying `sentiment_pipeline_metadata.json` records the export time, software version, target definition and evaluation result. Keep these files together. Only load Joblib files from a trusted source.

Text normalisation takes place outside the saved pipeline. The notebook and service both use [review_text.py](azure/src/review_text.py). For example, “It didn't work at all” and “It did not work at all” produce the same normalised input.

## How a request is handled

1. [Azure Functions](azure/function_app.py) parses the JSON request. The service requires a non-empty string of at most 10,000 characters after trimming.
2. The [predictor](azure/src/predictor.py) normalises the review and rejects text that becomes empty.
3. The fitted pipeline computes the class probabilities. The response includes the predicted class, its probability as `confidence`, all three probabilities and the model identifier.

The [loader](azure/src/model_loader.py) caches the model and metadata within the worker process. It uses an explicit model version when available. For the supplied notebook export, it prefixes the UTC export timestamp with `export-`. This identifies the export and does not verify the contents of the binary.

## Local execution

Docker Compose runs Streamlit, the Python function host and Azurite, which emulates Azure Storage. Streamlit reads the exported tables from a read-only mount. For each submitted review it sends an HTTP request to the function host at `http://function:80/api/predict`. Only the function host loads the model. The function image includes the model files at build time. Rebuild it after replacing either file. The [Docker guide](azure/DOCKER.md) covers local HTTP checks. Validation covered local containers only.

## How the assistant uses evidence

[Streamlit](app/investigation.py) keeps the last five results in session memory. Each question starts with fresh [graph state](app/agent/graph.py). Previous questions supply no context. The configured local model is Qwen3 4B Instruct 2507 (Q4_K_M). The graph uses [instructions](app/agent/prompts.py), [tool schemas](app/agent/tools.py) and [evidence rules](app/agent/evidence.py).

| Tool | Source | Decision supported |
|---|---|---|
| `rank_issues` | Topic summary | Order topics by volume, parent products or negative share. |
| `get_issue_statistics` | Topic summary | Check counts and the analyst's actionability judgement. |
| `compare_issues` | Topic summary | Read named topics side by side. |
| `get_representative_reviews` | Representative reviews | Inspect wording and recorded ratings. |
| `predict_sentiment` | Sentiment API | Classify text supplied in the question. |

A comparison that matches two known labels or recognised short forms can go directly to Python. For other questions the model can request tools and use their results to choose another step. The graph checks names and argument keys before execution, allows one correction for these errors and stops repeated calls. It limits model-requested tool calls to five. Tool schemas validate values. If a request yields no evidence, the interface prompts the user to ask about reviews.

### Why some answers come directly from Python

During a local check, the Instruct model selected the correct topic by negative share but supplied an invented quotation in six repetitions of the same question. It had only requested the ranking. For supported quote requests with a single ranked topic or a single topic lookup, Python now retrieves the examples and inserts the first exported comment verbatim. The trace marks this step as `evidence_rule`. The model never needs to reconstruct that quote.

For a single sentiment prediction, Python displays the validated label and score immediately. This avoids applying the quotation check to a new review that did not come from the notebook. In the local Docker check, the dashboard and assistant both returned Negative with a score of 0.978192 for the Durability example.

### Limits of the checks

The app tests exercise scripted decisions and simulated service responses. Separate live checks covered a ranking with one quote, a named comparison, a topic count, a new review and an unrelated question. These were development examples, not a held-out evaluation of the assistant. English phrase matching can miss paraphrases. The quotation check examines double-quoted passages and cannot verify every generated claim. Review the evidence before acting. The exported examples illustrate topics and do not support a search over every review.
