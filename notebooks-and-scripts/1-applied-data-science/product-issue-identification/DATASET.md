# Review data

The project uses [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) from the McAuley Lab at UC San Diego. The only required download is the [All_Beauty review file](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl). Each line contains one JSON record.

## Download and verify the reviews

Run these commands in PowerShell from the directory containing this file. The download can resume after an interruption.

```powershell
New-Item -ItemType Directory -Force -Path .\data\raw, .\data\processed
$file = ".\data\raw\All_Beauty.jsonl"
$url = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/All_Beauty.jsonl"
curl.exe -fL -C - $url -o $file
if ($LASTEXITCODE -ne 0) { throw "Download failed." }
$expected = "36CA7C48440A8247B2DCA0174D095238422B506A8A80C114DCA722B7715F1C94"
if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $expected) {
    throw "The file differs from the source used for this analysis."
}
```

The reference file contains 326,611,506 bytes. The download URL follows the source repository's main branch. If the checksum changes, check the source revision before comparing results.

## Local files

| Path | Purpose |
|:---:|:---:|
| `data/raw/All_Beauty.jsonl` | Original review records |
| `data/processed/all-beauty-sample.jsonl` | Reusable sample of 50,000 reviews |
| `data/processed/all-beauty-sample-metadata.json` | Information used to check the cached sample |
| `data/processed/sentiment-test-predictions.csv.gz` | Predictions for held-out reviews |

The notebook creates the processed files. Git excludes the local `data/` directory. Keep the same directory structure when restoring an archived copy. The Docker service only needs the exported model and metadata in `artifacts/`.

## Reference

Hou, Y., Li, J., He, Z., Yan, A., Chen, X., & McAuley, J. (2024). *Bridging Language and Items for Retrieval and Recommendation*. See the [dataset project page](https://amazon-reviews-2023.github.io/) for the publication and citation details.
