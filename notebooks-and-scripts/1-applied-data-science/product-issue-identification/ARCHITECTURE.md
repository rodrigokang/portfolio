# From review text to a sentiment prediction

## What the notebook estimates

The notebook assigns negative labels to one- and two-star reviews, neutral labels to three-star reviews and positive labels to four- and five-star reviews. A three-star review may contain both praise and criticism. The label describes the rating category and can miss those distinctions.

The primary evaluation groups reviews by `parent_asin` before splitting the data. Keeping each product on one side of the split tests how well the classifier generalises to unseen products. The reference model was fitted on 43,030 reviews covering 22,746 products. Macro F1 gives each class equal weight.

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
