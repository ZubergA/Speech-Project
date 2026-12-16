"""Run the local presentation coach from a fresh checkout."""

import os
import subprocess
import sys
import venv
from pathlib import Path

APP = Path(__file__).resolve().parent / "pelatih-presentasi-web"
ENV = APP / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main() -> int:
    if not (3, 10) <= sys.version_info[:2] <= (3, 13):
        sys.exit("Use Python 3.10–3.13 to run dev.py. Python 3.11 is recommended.")
    try:
        if not PYTHON.exists():
            print("Creating the local Python environment…", flush=True)
            venv.create(ENV, with_pip=True)
        print("Checking Whisper Base dependencies…", flush=True)
        subprocess.run(
            [PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", "requirements.txt"],
            cwd=APP,
            check=True,
        )
        return subprocess.call([PYTHON, "serve.py", "--buka"], cwd=APP)
    except subprocess.CalledProcessError as error:
        sys.exit(f"Setup failed (exit {error.returncode}). Check pip, venv and the error above.")
    except OSError as error:
        sys.exit(f"Could not start the presentation coach: {error}")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
