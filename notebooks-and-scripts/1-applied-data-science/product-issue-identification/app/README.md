# Explore customer reviews locally

Start Docker Desktop. On Windows, double-click `start.cmd` in this directory. The first build downloads the dependencies. Once the services are ready, the launcher opens [Streamlit](http://127.0.0.1:8502). Double-click `stop.cmd` when finished.

## Try the dashboard

1. **Overview** uses recorded star ratings to group reviews. Open the evaluation panel to see how often the model recognised each group on unseen products.
2. **Product Issues** shows themes in reviews with one to three stars. Select a topic and compare its share with the comments customers wrote. Topic membership is approximate.
3. **Sentiment Analysis** lets you edit an example or enter a review in English. Choose **Durability** and click **Analyse review**. The supplied export scored this example as negative (97.82%). Model scores are uncalibrated.
4. **Investigation Assistant** lets you ask an independent question in English. Choose **Find a customer quote** and open **View evidence**. Compare the displayed text with the source review. **Execution details** identifies the tools used and records elapsed times.

The first two views read the notebook tables mounted in read-only mode. The third sends the review to the local Azure Functions service over the Compose network. The function host loads the fitted classifier. The assistant keeps recent questions and evidence in session memory. The optional **Technical details** panel shows the HTTP status, elapsed request time, export identifier and response.

For manual start-up, troubleshooting and API checks, see the [Docker guide](../azure/DOCKER.md).

## Investigation Assistant

Run Ollama on the Windows host and pull the model once with
`ollama pull qwen3:4b-instruct-2507-q4_K_M`. Set OLLAMA_MODEL to try another
tool-capable model. Docker Desktop uses http://host.docker.internal:11434
by default. OLLAMA_DOCKER_URL overrides that address for Compose.

For a direct Windows run, use the following commands from the app directory.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run main.py --server.address 127.0.0.1 --server.port 8502
```

Stop the Compose app before reusing port 8502, or choose a different port.
The direct run uses OLLAMA_BASE_URL (default http://127.0.0.1:11434).
Sentiment predictions need the local Azure Functions service on port 7071.
Topic queries use the notebook exports and can run without Azure Functions.
If the container cannot reach Ollama, use the direct Windows run to check
the model connection separately. Restart Streamlit after replacing the CSVs.

Each question starts independently. The last five results, including any
submitted review text, remain visible in the current session until cleared
or the session ends. Use View evidence to check the source rows and
Execution details to inspect model calls and rule-based steps.
When two known topics are explicitly named in a supported comparison,
Python can retrieve both rows directly. For a single ranked topic with a
quote request, Python retrieves an exported review and formats the answer.
Other questions may use generated summaries. Check them against the evidence.


## Check the complete path

With Compose and Ollama running, select **Durability** in Sentiment Analysis. Then enter the following request in Investigation Assistant.

> Classify the sentiment of the following customer review. Terrible quality. It stopped working after two days.

For the supplied export, both views should report Negative and 97.82%. Check that the assistant lists `predict_sentiment` in Execution details. The top score describes the classifier output. It does not measure the probability of a product fault.
