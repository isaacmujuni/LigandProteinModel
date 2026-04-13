"""
Dataset download utilities.

Usage:
    python data/download.py --dataset pdbbind --output data/raw/
    python data/download.py --dataset bindingdb --output data/raw/
    python data/download.py --dataset chembl --output data/raw/
"""

from __future__ import annotations

import argparse
import os
import urllib.request
from pathlib import Path

import requests
from tqdm import tqdm

DATASET_URLS = {
    # Curated PDBbind subset (general set) — requires manual registration at pdbbind.org.cn
    "pdbbind": {
        "info": "http://www.pdbbind.org.cn",
        "note": (
            "PDBbind requires manual download after registration at "
            "http://www.pdbbind.org.cn. Download 'PDBbind_v2020_plain_text_index.tar.gz' "
            "and place it in the output directory."
        ),
    },
    # BindingDB TSV download (all Kd data)
    "bindingdb": {
        "url": "https://www.bindingdb.org/bind/downloads/BindingDB_All_202401.tsv.zip",
        "filename": "BindingDB_All.tsv.zip",
    },
    # ChEMBL SQLite download
    "chembl": {
        "url": "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_34_sqlite.tar.gz",
        "filename": "chembl_34_sqlite.tar.gz",
    },
    # DUD-E decoys + actives
    "dude": {
        "url": "http://dude.docking.org/db/subsets/all/all.tar.gz",
        "filename": "dude_all.tar.gz",
    },
}


def _download_file(url: str, dest_path: str) -> None:
    """Downloads a file with a tqdm progress bar."""
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as f, tqdm(
        desc=os.path.basename(dest_path),
        total=total,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))


def download_dataset(dataset: str, output_dir: str) -> None:
    """Downloads the specified dataset to output_dir."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    info = DATASET_URLS.get(dataset)

    if info is None:
        raise ValueError(
            f"Unknown dataset '{dataset}'. "
            f"Choose from: {list(DATASET_URLS.keys())}"
        )

    if "note" in info:
        print(f"[{dataset}] Manual download required:")
        print(f"  {info['note']}")
        return

    url = info["url"]
    dest = os.path.join(output_dir, info["filename"])

    if os.path.exists(dest):
        print(f"[{dataset}] Already downloaded: {dest}")
        return

    print(f"[{dataset}] Downloading from {url} ...")
    _download_file(url, dest)
    print(f"[{dataset}] Saved to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download ligand-protein datasets.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_URLS.keys()),
        required=True,
        help="Dataset to download.",
    )
    parser.add_argument(
        "--output",
        default="data/raw",
        help="Output directory for downloaded files.",
    )
    args = parser.parse_args()
    download_dataset(args.dataset, args.output)
