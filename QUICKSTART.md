# Local quick start

Use Python 3.13 and run from the repository root.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts/train_v4.py
python -m pytest -q
python scripts/run_local.py
~~~

Open http://127.0.0.1:8501. API docs: http://127.0.0.1:8001/api/docs.
Ctrl+C stops both services. No demo credentials are required for this local research workspace.

If ports are busy, stop the existing instance before starting another. If model artifacts are missing, the dashboard gives the training command instead of generating substitute predictions.
Restart the services after retraining, then use Refresh experiment in the sidebar.

For separate service commands and scientific limitations, read README.md.
