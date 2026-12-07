"""Launch both local services; Ctrl+C shuts down both child processes."""
from pathlib import Path
import os
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    if not (ROOT / "models/v4/bundle.joblib").exists():
        raise SystemExit("Run python scripts/train_v4.py first.")
    for port in [8001, 8501]:
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} is already in use. Stop the existing instance first.")
    commands = [
        [sys.executable, "-m", "uvicorn", "backend.server:app", "--host", "127.0.0.1", "--port", "8001"],
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1", "--server.port", "8501", "--server.headless", "true"],
    ]
    children = []
    try:
        for command in commands:
            children.append(subprocess.Popen(command, cwd=ROOT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
        print("CellScope: http://127.0.0.1:8501 | API: http://127.0.0.1:8001/api/docs", flush=True)
        print("Press Ctrl+C to stop both services.", flush=True)
        while all(child.poll() is None for child in children):
            time.sleep(.5)
        raise SystemExit("A service exited. Check the log output above.")
    except KeyboardInterrupt:
        print("Stopping CellScope…")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    main()
