FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY llmpipe ./llmpipe
RUN pip install --no-cache-dir .
COPY export ./export

ENV PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "python -m llmpipe serve --export export/* --host 0.0.0.0 --port ${PORT}"]
