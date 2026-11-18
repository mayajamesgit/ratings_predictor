"""Build data/processed/seasons.csv from the IMDb files in data/raw/.

    python scripts/build_season_table.py                # full data
    python scripts/build_season_table.py --sample 500   # 500 random series, quick test
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from season_table import build_season_table, load_tsv  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--raw", default=ROOT / "data/raw")
p.add_argument("--out", default=ROOT / "data/processed/seasons.csv")
p.add_argument("--sample", type=int, help="keep only this many random series")
p.add_argument("--min-votes", type=int, default=20)
args = p.parse_args()

episodes = load_tsv(f"{args.raw}/title.episode.tsv.gz")
if args.sample:
    keep = episodes["parentTconst"].drop_duplicates().sample(args.sample, random_state=0)
    episodes = episodes[episodes["parentTconst"].isin(keep)]
ratings = load_tsv(f"{args.raw}/title.ratings.tsv.gz")
ratings = ratings.astype({"averageRating": float, "numVotes": int})
basics = load_tsv(f"{args.raw}/title.basics.tsv.gz", usecols=["tconst", "titleType", "startYear"])

report = {}
table = build_season_table(episodes, ratings, basics, min_votes=args.min_votes, report=report)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
table.to_csv(args.out, index=False)
print(json.dumps(report, indent=2))
print(f"wrote {len(table)} rows to {args.out}")
