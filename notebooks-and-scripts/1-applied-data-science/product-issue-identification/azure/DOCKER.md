# Run the sentiment API locally

Start Docker Desktop with Linux containers and open PowerShell in this `azure` directory. The build uses the parent directory as its context so it can copy the two files in `../artifacts/`. The [build exclusions](../.dockerignore) keep training data out of the build context.

## Start the services

```powershell
docker compose config --quiet
docker compose up -d --build
docker compose ps
```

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

## Stop the services

```powershell
docker compose down
```

This leaves the named Azurite volume in place for the next session.
