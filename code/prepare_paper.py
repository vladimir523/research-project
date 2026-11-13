"""Single entry point to rebuild figures and tables from saved results."""
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent


def main():
    for name in ["experiment1.py", "experiment2.py", "experiment3.py",
                 "rate_approximation.py", "summary_table.py"]:
        subprocess.run([sys.executable, str(CODE / name)], check=True)
    print("All paper figures, tables and statistical summaries rebuilt.")


if __name__ == "__main__":
    main()
