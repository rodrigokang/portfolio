# Explore customer reviews locally

Start Docker Desktop. On Windows, double-click `start.cmd` in this directory. The first build downloads the dependencies. Once the services are ready, the launcher opens [Streamlit](http://127.0.0.1:8502). Double-click `stop.cmd` when finished.

## Try the dashboard

1. **Overview** uses recorded star ratings to group reviews. Open the evaluation panel to see how often the model recognised each group on unseen products.
2. **Product Issues** shows themes in reviews with one to three stars. Select a topic and compare its share with the comments customers wrote. Topic membership is approximate.
3. **Sentiment Analysis** lets you edit an example or enter a review in English. Choose **Durability** and click **Analyse review**. The supplied export scored this example as negative (97.82%). Model scores are uncalibrated.

The first two views read the notebook tables mounted in read-only mode. The third sends the review to the local Azure Functions service over the Compose network. The dashboard has no model file and does not store submitted reviews. The optional **Technical details** panel shows the HTTP status, elapsed request time, export identifier and response.

For manual start-up, troubleshooting and API checks, see the [Docker guide](../azure/DOCKER.md).
