# Section 4: Deployment and Basic MLOps

The Flask app (Section 2) runs in a **Docker container** on our VM.

| File | What it does |
|---|---|
| `Dockerfile` | Builds the image: Python 3.12 slim + pinned `requirements.txt` + the app code (`2_web_app/`) + saved artifacts (`artifacts/`) |
| `docker-compose.yml` | Builds and runs the container with one command, maps port 5000, and restarts it automatically |
| `../.dockerignore` | Keeps data, notebooks, the virtualenv and git history out of the image |

## Deploy
From the project root:
```bash
docker compose -f 4_deployment_mlops/docker-compose.yml up -d --build   # build and start
docker compose -f 4_deployment_mlops/docker-compose.yml logs -f         # view logs
docker compose -f 4_deployment_mlops/docker-compose.yml down            # stop
```
Then open `http://<server-address>:5000`.

**Live app:** http://119.13.188.160:5000 (use `http://`, not `https://`)

## Basic MLOps practices
- **No retraining at prediction time:** the image contains only the saved model and explainers (`artifacts/`). Training data and notebooks are excluded.
- **Pinned dependencies:** exact versions in `requirements.txt`, the same ones used for training.
- **Reproducible environment:** the Docker image runs the same way on any machine.
- **Experiment records:** grid-search results in `1_data_and_models/experiments/`, explanation results in `3_explanation_evaluation/`.
- **Automatic restart:** `restart: unless-stopped` brings the app back after a crash or VM reboot.

## Deployment challenges
1. **LIME explainer could not be saved with pickle/joblib** (it contains a lambda function). Solved by saving it with `dill`.
2. **Container failed to start: `No module named 'pyarrow'`.** pandas 3 needs pyarrow to load our saved DataFrames. It was installed on our machine only as a side effect of other tools, so it was missing from `requirements.txt`. Building a clean container exposed this; we added `pyarrow==26.0.1`.
3. **Port 80 is already used** by Apache on the VM, so the app is published on port 5000.
4. **"Can't access it publicly":** the container was bound to `0.0.0.0` all along. The VM's address `172.16.5.57` is private, so the app must be opened through the VM's public (floating) IP `119.13.188.160`, using plain `http://`.
