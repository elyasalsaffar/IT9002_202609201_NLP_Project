"""Lets the three notebooks run in Google Colab, where every notebook starts on a new, empty computer.

start()  brings in the files that the earlier notebooks made
finish() keeps this notebook's files for the next one

If the repository already holds the final results, nothing is written to Google Drive.
"""
import glob
import os
import re
import shutil
import sys

from config import DATASET_URL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_COLAB = "google.colab" in sys.modules
DRIVE = "/content/drive/MyDrive/NLP_Project_results"
FOLDERS = ["results", "figures"]
_state = {"drive": False}


def _copy(src, dst):
    for folder in FOLDERS:
        if os.path.isdir(f"{src}/{folder}"):
            shutil.copytree(f"{src}/{folder}", f"{dst}/{folder}", dirs_exist_ok=True)


def _get_dataset():
    """Download the processed dataset from Google Drive if it is not here yet."""
    target = os.path.join(ROOT, "data", "processed")
    if os.path.exists(f"{target}/task1_train.csv"):
        return
    import gdown
    import zipfile
    file_id = re.search(r"/d/([\w-]+)", DATASET_URL).group(1)
    archive = os.path.join(ROOT, "data", "dataset.zip")
    gdown.download(id=file_id, output=archive, quiet=True)
    zipfile.ZipFile(archive).extractall(os.path.join(ROOT, "data", "download"))
    os.makedirs(target, exist_ok=True)
    for path in glob.glob(os.path.join(ROOT, "data", "download", "**", "task1_*.csv"), recursive=True):
        shutil.copy(path, target)
    print("Dataset downloaded from Google Drive.")


def start(name):
    complete = os.path.exists(f"{ROOT}/results/final_comparison.csv")
    if IN_COLAB and not complete:
        from google.colab import drive
        drive.mount("/content/drive")
        os.makedirs(DRIVE, exist_ok=True)
        _state["drive"] = True
        if name != "Task1":
            _copy(DRIVE, ROOT)
    if name != "Task1":
        _get_dataset()
    print(f"{name} is ready.")


def finish(name):
    if _state["drive"]:
        _copy(ROOT, DRIVE)
        print(f"{name} is finished. Its results are saved in Google Drive, folder NLP_Project_results.")
        if name == "LLM":
            archive = shutil.make_archive("/content/results_to_send", "zip", DRIVE)
            from google.colab import files
            files.download(archive)
    else:
        print(f"{name} is finished. Its results are in the folders 'results' and 'figures'.")
