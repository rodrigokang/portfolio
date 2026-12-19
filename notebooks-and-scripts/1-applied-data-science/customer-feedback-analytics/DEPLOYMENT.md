# Running Customer Feedback Analytics locally

Docker Compose runs Streamlit and Ollama. Streamlit reads a small analytical export and a semantic index, retrieves review passages and asks Qwen to select excerpts. Spark runs separately during data preparation.

Run the commands below in Bash from the directory containing `compose.yaml`. The tested setup used Ubuntu under WSL 2, Docker Desktop with Ubuntu integration and CPU inference. The first build and model download require internet access. Keep ports 8501 and 11434 available.

## 1. Configure the shell

Run these exports in each new shell unless the variables are already set. Use the Linux file system for data under WSL. Docker Compose needs the host path even when the app uses `/data` inside its container.

```bash
export CUSTOMER_FEEDBACK_DATA_DIR="$HOME/customer-feedback-data"
export CUSTOMER_FEEDBACK_LLM="qwen2.5:1.5b"
docker version
docker compose version
```

If you already have matching `processed/serving` and `processed/semantic` directories, skip to [step 3](#3-start-the-application). Conda and Java are only needed for the local preparation workflow described below. You can copy these directories from a previous run, preserving their names. The application needs only these six files.

| Directory | Required files |
|---|---|
| `processed/serving` | `summary.json`, `priority_products.csv`, `priority_product_monthly_metrics.csv` |
| `processed/semantic` | `manifest.json`, `chunks.jsonl`, `embeddings.npz` |

Use an export and index derived from the same pipeline run. Both directories are mounted read-only under `/data/processed`.

## 2. Prepare data if starting from raw reviews

For a fresh setup, follow [the download instructions](DATASET.md#download-the-source-files) in the same shell, then return here. This step requires Conda, disk space for raw data, intermediate Delta tables and temporary Spark files, and the source files described in [DATASET.md](DATASET.md). The full dataset used about 13 GiB for raw files and 17 GiB for intermediate tables in one local run. Allow additional space for downloads, the Python environment, Docker images and working files.

```bash
conda env create -f environment.yml
conda activate customer-feedback
python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[processing,semantic,app,test]"
export SPARK_MASTER='local[2]'
export SPARK_DRIVER_MEMORY=2g
export SPARK_SHUFFLE_PARTITIONS=128
mkdir -p "$HOME/spark-local" "$CUSTOMER_FEEDBACK_DATA_DIR/raw"
```

The Spark settings above were tested on a laptop with 3.8 GiB available to WSL. Reapply the three Spark exports if you reopen the shell before processing. For notebooks, select the `customer-feedback` kernel and launch Jupyter from the configured shell.

To check the environment independently, run `python scripts/check_spark.py` and `python scripts/check_delta.py`. The second script writes a small test table.

Run the stages sequentially on a fresh data directory. If a stage fails, resolve the error before continuing. Keep existing outputs unless you intend to replace them.

```bash
python -m pytest tests -q &&
python scripts/run_pipeline.py --stage bronze &&
python scripts/run_pipeline.py --stage silver &&
python scripts/run_pipeline.py --stage gold &&
python scripts/run_pipeline.py --stage semantic &&
python scripts/export_serving_data.py
```

## 3. Start the application

Run `docker compose config` to inspect the resolved paths. If a standalone Ollama container occupies port 11434, stop that container first. For the original development setup the command was `docker stop customer-feedback-ollama`.

Compose expects an external volume. Creating the named volume below also works when the volume already exists. The block checks for a local model before downloading weights. Stop if any command fails.

```bash
(
    set -e
    docker compose config --quiet
    docker volume create customer-feedback-ollama-data
    docker compose build app
    docker compose up -d --wait ollama
    models=$(docker compose exec -T ollama ollama list)
    if ! printf '%s\n' "$models" | awk 'NR > 1 {print $1}' | grep -Fxq "$CUSTOMER_FEEDBACK_LLM"; then
        docker compose exec -T ollama ollama pull "$CUSTOMER_FEEDBACK_LLM"
    fi
    docker compose up -d --wait
    docker compose ps
)
```

Both services should show `healthy`. The host publishes the ports on loopback. Inside the Compose network the app contacts `http://ollama:11434`.

The app image includes the MiniLM embedding model and loads it offline at runtime. Ollama stores its language model separately. The tested model ID was `65ec06548149`. A later pull of the same tag may resolve to different weights.

## 4. Verify the deployment

Check the Streamlit health endpoint, then verify that the application container can read the mounted files and see the selected model.

```bash
curl -fsS http://localhost:8501/_stcore/health
docker compose exec -T app python - <<'PY'
import requests
from customer_feedback import config

response = requests.get(f"{config.ollama_url}/api/tags", timeout=10)
response.raise_for_status()
assert config.llm_name in [m["name"] for m in response.json()["models"]]
for folder, names in [
    (config.serving_dir, ["summary.json", "priority_products.csv",
                          "priority_product_monthly_metrics.csv"]),
    (config.semantic_dir, ["manifest.json", "chunks.jsonl", "embeddings.npz"]),
]:
    for name in names:
        with (folder / name).open("rb") as file:
            assert file.read(1), name
print("Model available and all six files readable.")
PY
```

Open [Streamlit](http://localhost:8501). For the tested dataset, Overview showed 23,668,864 reviews and 1,028,731 reviewed products. Product Analysis showed 1,074 reviews and 75.70% low ratings for `B0967V2TSG`.

In Feedback Assistant, ask “Do customers report problems with the tape failing to hold hair extensions in place?” for that product. Compare excerpts with the expanded evidence. Repeat for `B071VDGFGG` (hair rollers). The tested configuration returned `product_mismatch` with zero generation time.

For the five diagnostic cases, run the following separately from interactive inference to limit memory use.

```bash
docker compose exec -T app python scripts/check_rag.py
```

The diagnostic exits with code 1 for unexpected statuses or excerpts outside the manually labelled examples. Inspect flagged excerpts in context. See the [observed results](README.md#what-the-checks-established) for the limitations of this assessment.

## 5. Stop, restart and troubleshoot

Use these checks while the services are running.

```bash
docker compose logs --tail=50 app ollama
docker compose exec -T ollama ollama ps
docker stats --no-stream
free -h
```

If the app starts but cannot answer, check the selected model, file permissions and available memory. The first request may load model weights. In a single-user CPU trial, the first query took 48.38 seconds for retrieval and generation combined. A different follow-up query took 9.26 seconds. These are individual observations. After the checks, WSL reported 1.0 GiB of available memory and 629 MiB of swap in use.

To stop the services, run the first command. Run the second when you want to start them again.

```bash
docker compose down
docker compose up -d --wait
```

The external model volume and host data survive this restart. Reapply the exports in step 1 if you changed shells. After source or dependency changes, rebuild with `docker compose up -d --build --wait`.
