# Identifying Product Issues in Customer Reviews

**Sentiment Classification and Topic Modelling**

A quality team can start with a simple question. Which complaints deserve a closer look? Among reviews with one to three stars, **1,122** concerned durability and **705** concerned value for money. Durability accounted for more comments, but a larger share of value complaints carried one or two stars (94.75% versus 73.08%). Read the [examples](notebooks/output/tables/representative-topic-reviews.csv) alongside the [counts](notebooks/output/tables/topic-summary.csv) before deciding what to investigate.

I sampled 50,000 Amazon All_Beauty reviews and retained 43,030 for modelling. The classifier scored **0.674 macro F1** on 8,334 reviews of held-out products. It predicts rating groups from text. A separate analysis uses recorded ratings to select 12,985 comments for topic modelling. Neither measure estimates defect rates.

## Explore the results

- Read the [analysis](notebooks/product-issue-identification.html) or inspect the [notebook](notebooks/product-issue-identification.ipynb).
- To use the local dashboard, start Docker Desktop and run [start.cmd](app/start.cmd) on Windows. The [dashboard guide](app/README.md) covers all four views. The first three use the supplied exports and local service. For the assistant, start Ollama on the host and run `ollama pull qwen3:4b-instruct-2507-q4_K_M` once. Use [stop.cmd](app/stop.cmd) when finished.
- The [architecture notes](ARCHITECTURE.md) explain how the assistant selects tools, retrieves quotations and handles missing evidence. The [Docker guide](azure/DOCKER.md) includes service checks. All deployment checks used local containers.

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

Running all cells updates the tables, diagnostics and figures under `notebooks/output/` and replaces both files in `artifacts/`. Keep a copy of the supplied pair if you need to reproduce the original API responses. After training, save the notebook, refresh its HTML export from `notebooks/` with `python -m jupyter nbconvert --to html product-issue-identification.ipynb` and rebuild the Docker image to serve the new model.

## Run the service tests

From the project directory with the Conda environment active, run the following commands in PowerShell.

```powershell
Set-Location .\azure
python -m pip install -r requirements-dev.txt
python -m pytest tests -v
```

The tests cover text normalisation, request validation, prediction responses and model metadata. The [architecture notes](ARCHITECTURE.md) describe how the notebook and the HTTP service share preprocessing and model files.


## Run the dashboard and agent tests

In a separate PowerShell session, start at the project root with Python 3.11. Use a separate environment for the app if you also work on the notebook or function host.

```powershell
conda create -n review-dashboard python=3.11 pip -y
conda activate review-dashboard
Set-Location .\app
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use the exported tables, scripted model responses and simulated HTTP calls. For a live check with Ollama running, use `python -m agent.graph` from the same directory. The [dashboard walkthrough](app/README.md) also checks the connection to the sentiment service.
