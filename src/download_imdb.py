# Download the IMDb non-commercial dataset files

import argparse, sys
import requests

from src.paths import RAW_DIR, IMDB_FILES

BASE_URL = "https://datasets.imdbws.com/"
CHUNK_SIZE = 1 << 20  # 1 MiB


def download_file(name: str, force: bool = False) -> None:
    dest = RAW_DIR / name
    if dest.exists() and not force:
        print(f"[skip] {name} already exists")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    url = BASE_URL + name
    print(f"[get ] {url}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(CHUNK_SIZE):
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done / total
                    print(f"\r       {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:4.1f}%)",
                          end="", flush=True)
    print()
    tmp.rename(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the IMDb dataset files.")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in IMDB_FILES:
        download_file(name, force=args.force)
    print("Done. Files are in", RAW_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
