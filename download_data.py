"""Step 0: download the datasets from Kaggle into data/.

    python download_data.py              # RLVD and RAVDESS
    python download_data.py --only rlvd

Needs a Kaggle API token: Kaggle -> Settings -> API -> "Create New Token",
then save the downloaded kaggle.json as %USERPROFILE%\\.kaggle\\kaggle.json.

Datasets:
    Real Life Violence Situations  mohamedmustafa/real-life-violence-situations-dataset
    RAVDESS (speech audio)         uwrfkaggler/ravdess-emotional-speech-audio
The Kaggle archives contain each dataset twice; only one copy is kept.
Each zip is deleted after extraction to save disk space.
"""
import argparse
import shutil
import zipfile
from pathlib import Path

from vds import config as C

DATASETS = {
    "rlvd": "mohamedmustafa/real-life-violence-situations-dataset",
    "ravdess": "uwrfkaggler/ravdess-emotional-speech-audio",
}


def download(slug: str, dest: Path) -> Path:
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {slug} ...")
    api.dataset_download_files(slug, path=str(dest), unzip=False, quiet=False)
    zips = sorted(dest.glob("*.zip"), key=lambda p: p.stat().st_mtime)
    if not zips:
        raise SystemExit(f"No zip was downloaded for {slug}")
    return zips[-1]


def extract(zip_path: Path, dest: Path) -> None:
    print(f"Extracting {zip_path.name} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    zip_path.unlink()


def setup_rlvd(tmp: Path) -> None:
    if (C.RLVD_DIR / "Violence").is_dir() and (C.RLVD_DIR / "NonViolence").is_dir():
        print(f"RLVD already in {C.RLVD_DIR}")
        return
    extract(download(DATASETS["rlvd"], tmp), tmp)
    # Use the first folder that holds both class folders.
    found = next((p for p in sorted(tmp.rglob("*"), key=lambda p: len(p.parts))
                  if p.is_dir() and (p / "Violence").is_dir() and (p / "NonViolence").is_dir()), None)
    if found is None:
        raise SystemExit("Could not find Violence/ and NonViolence/ in the RLVD archive")
    C.RLVD_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(found), str(C.RLVD_DIR))
    for cls in C.CLASSES:
        print(f"  {cls}: {sum(1 for _ in (C.RLVD_DIR / cls).iterdir())} files")


def setup_ravdess(tmp: Path) -> None:
    if C.RAVDESS_DIR.is_dir() and any(C.RAVDESS_DIR.glob("Actor_*")):
        print(f"RAVDESS already in {C.RAVDESS_DIR}")
        return
    extract(download(DATASETS["ravdess"], tmp), tmp)
    C.RAVDESS_DIR.mkdir(parents=True, exist_ok=True)
    moved = set()
    for actor in sorted(tmp.rglob("Actor_*"), key=lambda p: len(p.parts)):
        if actor.is_dir() and actor.name not in moved:
            shutil.move(str(actor), str(C.RAVDESS_DIR / actor.name))
            moved.add(actor.name)
    print(f"  {len(moved)} actors, {len(list(C.RAVDESS_DIR.rglob('*.wav')))} wav files")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(DATASETS))
    args = ap.parse_args()
    data = C.ROOT / "data"
    for name, fn in [("rlvd", setup_rlvd), ("ravdess", setup_ravdess)]:
        if args.only and args.only != name:
            continue
        tmp = data / f"_download_{name}"
        try:
            fn(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
