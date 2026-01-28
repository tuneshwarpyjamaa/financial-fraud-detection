"""This script gets the data from Kaggle and then runs the fraud check.

How to use:
    python run_with_data.py

Important:
- You need the 'kaggle' tool and your Kaggle login info (kaggle.json file in ~/.kaggle or
  set KAGGLE_USERNAME and KAGGLE_KEY in your environment).
"""
import sys
import os
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from download_dataset import download_dataset


def run():
    print("Getting the data file...")
    try:
        data_path = download_dataset()
        print(f"Data is ready here: {data_path}")
    except FileNotFoundError as e:
        print(str(e))
        print("Go to https://www.kaggle.com/docs/api for setup help.")
        return 1
    except Exception as e:
        print(f"Could not get the data: {e}")
        return 1

    # Now run the main pipeline
    print("Now starting the fraud check...")
    try:
        import main
        exit_code = main.main()
        return exit_code
    except Exception as e:
        print(f"Problem during check: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    code = run()
    sys.exit(code)
