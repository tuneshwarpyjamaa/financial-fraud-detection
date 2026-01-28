"""Runner script: download dataset from Kaggle then run the project.

Usage:
    python run_with_data.py

Notes:
- Requires `kaggle` package and valid Kaggle credentials (kaggle.json in ~/.kaggle or
  env vars `KAGGLE_USERNAME` and `KAGGLE_KEY`).
"""
import sys
import os
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from download_dataset import download_dataset


def run():
    print("Checking/downloading dataset...")
    try:
        data_path = download_dataset()
        print(f"Dataset ready at: {data_path}")
    except FileNotFoundError as e:
        print(str(e))
        print("Follow instructions at https://www.kaggle.com/docs/api to configure credentials.")
        return 1
    except Exception as e:
        print(f"Failed to download dataset: {e}")
        return 1

    # Now run the main pipeline
    print("Starting main pipeline...")
    try:
        import main
        exit_code = main.main()
        return exit_code
    except Exception as e:
        print(f"Error running main: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    code = run()
    sys.exit(code)
