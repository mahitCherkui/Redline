# One image, three entrypoints (pipeline / api / dashboard), selected by the compose service.
FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e ".[llm,quant,ops,dashboard]"
COPY dashboard ./dashboard
COPY eval ./eval
RUN useradd --create-home redline && chown -R redline /app
USER redline
ENV REDLINE_DATA_DIR=/data REDLINE_REPORTS_DIR=/data/reports

FROM base AS pipeline
ENTRYPOINT ["redline"]
CMD ["run"]

FROM base AS api
EXPOSE 8000
HEALTHCHECK CMD python -c "import httpx; httpx.get('http://localhost:8000/health').raise_for_status()"
CMD ["uvicorn", "redline.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

FROM base AS dashboard
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0"]
