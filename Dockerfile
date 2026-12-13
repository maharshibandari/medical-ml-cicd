FROM python:3.11-slim

WORKDIR /app
COPY . /app

# Train at build time so the container needs no network and no dataset download at run time.
RUN python -m medml.cli train --out model.json

EXPOSE 8000
CMD ["python", "-m", "medml.cli", "serve", "--model", "model.json", "--port", "8000", "--threshold", "0.5"]
