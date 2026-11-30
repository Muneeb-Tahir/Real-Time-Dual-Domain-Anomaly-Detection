"""
Single-command launcher for VectoGuard-PK Interactive Classroom Live Demo & Examiner Mode.

Usage:
    python run_demo.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT / "dashboard" / "app.py"


def main():
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP_PATH)]
    print("=" * 76)
    print("  VectoGuard-PK — Interactive Classroom Live Demo & Pipeline Visualizer")
    print(f"  Command: {' '.join(cmd)}")
    print("=" * 76)
    subprocess.run(cmd, cwd=str(ROOT), check=False)


if __name__ == "__main__":
    main()

