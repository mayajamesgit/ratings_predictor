# Shared file locations so every script reads and writes the same places.

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TVMAZE_CACHE_DIR = RAW_DIR / "tvmaze"

IMDB_FILES = [
    "title.basics.tsv.gz",
    "title.episodes.tsv.gz",
    "title.ratings.tsv.gz",
    "title.crew.tsv.gz",
    "title.principals.tsv.gz",
]

