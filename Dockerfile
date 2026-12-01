# Inn on Wheels - Advisor Copilot (fictional brand, simulated data)
#   Easiest:     docker compose up --build                     -> http://localhost:8501
#   Or by hand:  docker build -t inn-on-wheels-copilot .
#                docker run --rm -p 8501:8501 inn-on-wheels-copilot
#   Claude mode: set ANTHROPIC_API_KEY in your shell or a .env file before starting
FROM python:3.12-slim

# libgomp1: LightGBM | g++: lets PyTensor (PyMC) compile fast C code
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[llm]" \
    && python -m spacy download en_core_web_md

COPY config ./config
COPY app ./app

# Build the simulated world and the step 3 invite list inside the image (no data is copied in).
RUN python -m atelier.sim.cli && python -m atelier.step3 --seeds 1

# Run as a non-root user. /app/approvals holds the approval log (a volume in docker-compose.yml).
RUN useradd --create-home copilot && mkdir -p /app/approvals && chown -R copilot /app
USER copilot
ENV ATELIER_APPROVED_LOG=/app/approvals/approved_invitations.jsonl

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/advisor_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
