# Docker image for the Flask web app (Section 2).
# Build it from the PROJECT ROOT (see docker-compose.yml), because it needs
# requirements.txt, 2_web_app/ and artifacts/.

# 1) Start from a small official Python image (same Python version we used)
FROM python:3.12-slim

# 2) All our files go in /app inside the container
WORKDIR /app

# 3) Install the Python libraries first (Docker caches this step, so rebuilds are fast)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4) Copy only what the app needs: the app code and the saved model + explainers
#    (no training data or notebooks: the app never retrains)
COPY 2_web_app/ 2_web_app/
COPY artifacts/ artifacts/

# 5) The app listens on port 5000 inside the container
EXPOSE 5000

# 6) Start the app with gunicorn (a production web server for Flask)
#    --workers 2: 2 separate copies of the app
#    --worker-class gthread --threads 4: each copy has 4 threads, so a browser that opens
#      a connection and leaves it idle blocks only one thread, not the whole app
#    --timeout 120: give LIME/SHAP enough time on slow requests
CMD ["gunicorn", "--chdir", "2_web_app", "--bind", "0.0.0.0:5000", "--workers", "2", "--worker-class", "gthread", "--threads", "4", "--timeout", "120", "app:app"]
