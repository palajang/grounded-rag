FROM python:3.13-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 MODEL_CACHE=/models

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY eval ./eval

# Run as a normal user, not root.
RUN useradd --create-home --uid 1000 app && mkdir -p /models /srv/docs && chown app /models /srv/docs
USER app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
