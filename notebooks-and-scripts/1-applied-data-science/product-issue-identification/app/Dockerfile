FROM python:3.11-slim
WORKDIR /project/app
COPY requirements.txt requirements-agent.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY main.py investigation.py ./
COPY agent/ ./agent/
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
EXPOSE 8502
CMD ["python", "-m", "streamlit", "run", "main.py", "--server.address=0.0.0.0", "--server.port=8502", "--server.headless=true", "--browser.gatherUsageStats=false"]
