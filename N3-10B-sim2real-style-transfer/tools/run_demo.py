"""Launch Streamlit using the active environment on Windows or Linux."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    root = Path(__file__).resolve().parents[1]
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", "app/demo.py",
                                     "--server.port", str(args.port)], cwd=root))


if __name__ == "__main__":
    main()
