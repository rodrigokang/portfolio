# Identifying Product Issues in Customer Reviews

**Sentiment Classification and Topic Modelling**

Which reviews warrant a closer look, and what problems do customers describe? The [notebook](notebooks/product-issue-identification.ipynb) examines both questions using a sample of 50,000 Amazon reviews from the All_Beauty category. The [HTML export](notebooks/product-issue-identification.html) includes the results.

The sentiment classifier achieved a macro F1 score of **0.674** on reviews of products excluded from training. The labels come from star ratings, so the score measures agreement with rating categories. A separate analysis groups one- to three-star reviews into topics. The [topic summary](notebooks/output/tables/topic-summary.csv) and [representative reviews](notebooks/output/tables/representative-topic-reviews.csv) help assess what each group means.

## Explore the results

Start Docker Desktop and double-click [app/start.cmd](app/start.cmd) on Windows. The [dashboard](http://127.0.0.1:8502) opens when the services are ready. Browse topics, read customer comments or submit a review to the sentiment API. Use [app/stop.cmd](app/stop.cmd) to shut down the services. See the [dashboard guide](app/README.md) for a short walkthrough.

## Try the sentiment API

The repository includes the fitted classifier and its metadata. With Docker Desktop running, follow the [local Docker guide](azure/DOCKER.md) to score a review without downloading the dataset or training a model. The API returns a sentiment label and class probabilities. Topic modelling runs in the notebook.

## Reproduce the analysis

Start in the directory containing this README. Follow the [dataset guide](DATASET.md) to download the reviews. In PowerShell, create the environment and register the kernel once.

```powershell
conda create -n product-issue-identification python=3.11 pip -y
conda activate product-issue-identification
python -m pip install -r notebooks/requirements.txt
python -m ipykernel install --user --name product-issue-identification --display-name "Python (Product Issue Identification)"
```

From the same directory, start JupyterLab.

```powershell
conda activate product-issue-identification
Set-Location .\notebooks
python -m jupyterlab
```

Open `product-issue-identification.ipynb` and select **Python (Product Issue Identification)**. Keep the filename unchanged because the configuration cell uses it to locate the project.

Running all cells updates the tables, diagnostics and figures under `notebooks/output/` and replaces both files in `artifacts/`. Keep a copy of the supplied pair if you need to reproduce the original API responses. After training, save the notebook, refresh its HTML export and rebuild the Docker image to serve the new model.

## Run the service tests

From the project directory with the Conda environment active, run the following commands in PowerShell.

```powershell
Set-Location .\azure
python -m pip install -r requirements-dev.txt
python -m pytest tests -v
```

The tests cover text normalisation, request validation, prediction responses and model metadata. The [architecture notes](ARCHITECTURE.md) describe how the notebook and the HTTP service share preprocessing and model files.
