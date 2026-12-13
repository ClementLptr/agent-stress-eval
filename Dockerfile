FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY suites ./suites
COPY baselines ./baselines

RUN pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 appuser

USER appuser

ENTRYPOINT ["agent-eval"]
CMD ["--help"]
