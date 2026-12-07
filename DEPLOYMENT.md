# Deployment notes

The supported configuration is a local research demo, with both services bound to 127.0.0.1.

## Separate services

Backend:
~~~sh
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
~~~

Dashboard:
~~~sh
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
~~~

Set BACKEND_URL on the dashboard process if the API uses another address. Both services must use the pinned requirements and the same generated v4 artifacts (`models/v4/`, `outputs/v4/`). A platform deployment needs two services (the old Streamlit-only Procfile is in `legacy/misc/`).

## Before any public deployment

Add real authentication, TLS, restrictive network access, upload request limits and an appropriate secret-management mechanism. This repository does not claim to provide those production controls. Do not expose the local service unchanged to the public internet.

The models are pickle/joblib artifacts: only load trusted files produced by the local training script. Dependency changes require retraining and verification.

## Troubleshooting

- API reports degraded: read its error, run `python scripts/train_v4.py` and restart.
- Dashboard cannot connect: check BACKEND_URL and the backend health endpoint.
- Artifact metrics changed: restart backend and select Refresh experiment in the dashboard.
- Windows sandbox hangs at asyncio startup: local event loops use loopback sockets; run in a normal local terminal with loopback permitted. Do not disable operating-system security controls.
