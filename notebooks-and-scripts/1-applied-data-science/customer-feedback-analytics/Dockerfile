FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/feedback/.cache/huggingface \
    CUSTOMER_FEEDBACK_DATA_DIR=/data \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 feedback

WORKDIR /opt/feedback
COPY pyproject.toml ./
RUN python -m pip install "torch==2.16.0+cpu" --index-url https://download.pytorch.org/whl/cpu

COPY src/customer_feedback/ ./src/customer_feedback/
RUN python -m pip install ".[semantic,app]" && python -m pip check
USER feedback
RUN python -c "from customer_feedback.config import embedding_model_name; from sentence_transformers import SentenceTransformer; SentenceTransformer(embedding_model_name, device='cpu')"
ENV HF_HUB_OFFLINE=1
RUN python -c "from customer_feedback.config import embedding_model_name; from customer_feedback.rag import answer_question; from sentence_transformers import SentenceTransformer; SentenceTransformer(embedding_model_name, device='cpu')"

COPY app/main.py ./app/main.py
COPY scripts/check_rag.py ./scripts/check_rag.py
EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
