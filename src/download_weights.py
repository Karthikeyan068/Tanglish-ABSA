"""Download trained Tanglish-ABSA model weights from GitHub Release v1.0."""

import argparse
import os
import urllib.request
import zipfile

RELEASE_BASE = "https://github.com/Karthikeyan068/Tanglish-ABSA/releases/download/v1.0"
GATED_FOLDS = [f"best_gated_fold{i}.pt" for i in range(1, 6)]
PRETRAINED_ZIP = "xlm-roberta-tanglish.zip"


def download_file(url: str, dest_path: str) -> None:
    """Download a file from url to dest_path with basic MB progress output."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"[skip] {dest_path} already exists.")
        return

    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    tmp_path = dest_path + ".part"
    print(f"[download] {url} -> {dest_path}")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100.0, downloaded * 100.0 / total_size)
            mb_done = downloaded / (1024 * 1024)
            mb_tot = total_size / (1024 * 1024)
            print(f"\r  {mb_done:6.1f} / {mb_tot:6.1f} MB ({pct:5.1f}%)", end="", flush=True)

    urllib.request.urlretrieve(url, tmp_path, reporthook=_progress)
    print()
    os.replace(tmp_path, dest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download trained checkpoints from GitHub Release v1.0")
    parser.add_argument(
        "--include-pretrained",
        action="store_true",
        help="Also download and extract the domain-adapted xlm-roberta-tanglish weights.",
    )
    args = parser.parse_args()

    for fname in GATED_FOLDS:
        download_file(f"{RELEASE_BASE}/{fname}", os.path.join("checkpoints", fname))

    if args.include_pretrained:
        zip_path = PRETRAINED_ZIP
        download_file(f"{RELEASE_BASE}/{PRETRAINED_ZIP}", zip_path)
        print(f"[extract] Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(".")
        os.remove(zip_path)

    print("All requested weights are ready.")


if __name__ == "__main__":
    main()
