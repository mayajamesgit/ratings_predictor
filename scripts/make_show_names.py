# saves the real show names for the demo (so it doesn't have to read the huge title.basics file)
# run from the project folder: python3 scripts/make_show_names.py

import pandas as pd

# the shows that have predictions (validation + test)
m1 = pd.read_csv("shared/m1_predictions.csv", dtype={"series_id": str})
show_ids = set(m1["series_id"])

names = []
for chunk in pd.read_csv("data/raw/title.basics.tsv.gz", sep="\t", na_values="\\N", quoting=3,
                         usecols=["tconst", "primaryTitle", "startYear"], dtype=str, chunksize=500000):
    names.append(chunk[chunk["tconst"].isin(show_ids)])
names = pd.concat(names)
names.columns = ["series_id", "name", "start_year"]

names.to_csv("shared/show_names.csv", index=False)
print("saved", len(names), "show names to shared/show_names.csv")
