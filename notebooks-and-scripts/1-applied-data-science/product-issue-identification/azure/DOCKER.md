# Run the dashboard and sentiment API locally

Start Docker Desktop with Linux containers and open PowerShell in this `azure` directory. The function build uses the parent directory as its context so it can copy the two files in `../artifacts/`. The [build exclusions](../.dockerignore) keep training data out of the build context.

## Start the services

```powershell
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 180
docker compose ps
```

Open [Streamlit](http://127.0.0.1:8502) for the [guided demo](../app/README.md). The dashboard image builds from `../app` and reads the CSV files in `../notebooks/output/tables` through a read-only mount. If startup fails, run `docker compose logs --tail=60 app function azurite`.

Compose publishes the API on 127.0.0.1 port 7071 and the Azurite services on loopback ports 10000–10002. The storage settings in Compose are for the local emulator. No Azure subscription is required.

## Check the model

Allow the function host to initialise, then run the following commands.

```powershell
$api = "http://127.0.0.1:7071/api"
Invoke-RestMethod -Uri "$api/health" | ConvertTo-Json
```

A successful response reports `healthy`, sets `model_loaded` to true and includes the model identifier. If startup fails, inspect `docker compose logs --tail=60 function azurite`.

## Score a review

```powershell
$body = @{ text = "It didn't work at all." } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/predict" -ContentType "application/json" -Body $body |
    ConvertTo-Json -Depth 4
```

The reference export returned `negative` with a confidence of 0.991844 for this example. Check that the model identifier matches the health response.

## Check an invalid request

In PowerShell 7, the following command displays the expected HTTP 400 response and its error message.

```powershell
Invoke-WebRequest -Method Post -Uri "$api/predict" -ContentType "application/json" -Body '{"text":"   "}' -SkipHttpErrorCheck |
    Select-Object StatusCode, Content
```

## Check the assistant from the app container

Start Ollama on the host and run `ollama pull qwen3:4b-instruct-2507-q4_K_M` once. The three Compose health checks do not test Ollama. From the same directory, check the model list and run one investigation.

```powershell
docker compose exec app python -c "import os, requests; r=requests.get(os.environ['OLLAMA_BASE_URL']+'/api/tags',timeout=10); r.raise_for_status(); print([m['name'] for m in r.json()['models']])"
docker compose exec app python -m agent.graph
```

The default question should return *Poor value for money*, 705 reviews and a quotation found in the [examples](../notebooks/output/tables/representative-topic-reviews.csv). The first request can take longer while the model loads. See the [dashboard guide](../app/README.md) for host settings and the classification check.

## Stop the services

```powershell
docker compose down
```

This leaves the named Azurite volume in place for the next session.
