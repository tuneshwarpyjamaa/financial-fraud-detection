"""Download dataset helper using the official Kaggle API and support `.env`.

This module exposes `download_dataset()` which downloads and extracts
the dataset `ealaxi/paysim1` into the project's `data/` directory by
default. It will attempt to load credentials from a `.env` file located
at the project root (if present) using `python-dotenv`. If the
environment variables `KAGGLE_USERNAME` and `KAGGLE_KEY` are present
but `~/.kaggle/kaggle.json` is missing, this module will write the
kaggle.json file so the Kaggle client can use it.
"""
from pathlib import Path
import os
import sys
import json

try:
	from dotenv import load_dotenv
except Exception:
	load_dotenv = None


def _load_dotenv_from_project_root():
	project_root = Path(__file__).resolve().parent
	dotenv_path = project_root / '.env'
	if dotenv_path.exists() and load_dotenv is not None:
		load_dotenv(dotenv_path=str(dotenv_path))


def _ensure_kaggle_json_from_env():
    """If KAGGLE_USERNAME and KAGGLE_KEY are present in env and
    ~/.kaggle/kaggle.json is missing, write the file for the Kaggle API.
    Returns True if file exists or was created, False otherwise.
    """
    username = os.environ.get('KAGGLE_USERNAME')
    key = os.environ.get('KAGGLE_KEY')
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'

    if kaggle_json.exists():
        return True

    if not username or not key:
        return False

    kaggle_dir.mkdir(parents=True, exist_ok=True)
    content = {'username': username, 'key': key}
    with kaggle_json.open('w', encoding='utf-8') as f:
        json.dump(content, f)

    # Try to set restrictive permissions where possible
    try:
        kaggle_json.chmod(0o600)
    except Exception:
        pass

    return True


def download_dataset(dataset: str = "ealaxi/paysim1", data_dir: str = "data") -> Path:
  """Download and extract a Kaggle dataset to `data_dir`.

  This function will attempt to load a `.env` at the project root, use
  environment variables `KAGGLE_USERNAME`/`KAGGLE_KEY` or `~/.kaggle/kaggle.json`.
  """
  # Load .env if available
  _load_dotenv_from_project_root()

  data_path = Path(data_dir)
  data_path.mkdir(parents=True, exist_ok=True)

  kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'

  # If kaggle.json doesn't exist but env vars are present, write kaggle.json
  if not kaggle_json.exists():
    created = _ensure_kaggle_json_from_env()
    if not created:
      raise FileNotFoundError(
        "Kaggle credentials not found. Create ~/.kaggle/kaggle.json, set KAGGLE_USERNAME and KAGGLE_KEY, or add them to a .env file in the project root."
      )

  from kaggle.api.kaggle_api_extended import KaggleApi
  api = KaggleApi()
  api.authenticate()

  try:
    api.dataset_download_files(dataset, path=str(data_path), unzip=True, quiet=False)
  except Exception as e:
    raise RuntimeError(f"Failed to download dataset '{dataset}': {e}")

  return data_path


if __name__ == "__main__":
	try:
		path = download_dataset()
		print("Dataset downloaded to:", path)
	except Exception as e:
		print("Error downloading dataset:", e)
		sys.exit(1)