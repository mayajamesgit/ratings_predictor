# Interactive demo: pick a show, see its past seasons and what M0, M1 and M2 predicted
#
# before running it (from the project folder):
#   cp shared/seasons.csv shared/content_features.csv data/processed/
#   python3 -m src.m2              # makes data/processed/m2_predictions.csv
#   python3 -m src.continuation    # optional, for the "another season?" part
#
# then:
#   streamlit run demo.py

import os
import random

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Next Season Ratings", layout="wide")


@st.cache_data
def load_data():
    seasons = pd.read_csv("shared/seasons.csv", dtype={"series_id": str})
    names = pd.read_csv("shared/show_names.csv", dtype={"series_id": str})
    m1 = pd.read_csv("shared/m1_predictions.csv", dtype={"series_id": str})
    m2 = pd.read_csv("data/processed/m2_predictions.csv", dtype={"series_id": str})

    # put all the predictions in one table
    preds = m1.merge(m2[["series_id", "target_season", "split", "m2_prediction"]],
                     on=["series_id", "target_season"])

    # M0 is just last season's rating
    last = seasons[["series_id", "season", "mean_rating"]].copy()
    last["target_season"] = last["season"] + 1
    last = last.rename(columns={"mean_rating": "m0_prediction"})
    preds = preds.merge(last[["series_id", "target_season", "m0_prediction"]],
                        on=["series_id", "target_season"])

    # chance of another season (only if the continuation classifier has been run)
    cont = None
    if os.path.exists("data/processed/continuation_predictions.csv"):
        cont = pd.read_csv("data/processed/continuation_predictions.csv", dtype={"series_id": str})
        # "chance" is the fixed (calibrated) chance, see src/continuation.py
        if "chance" not in cont.columns:
            cont = None
        else:
            cont = cont[["series_id", "season", "label", "chance"]]

    return seasons, names, preds, cont


if not os.path.exists("data/processed/m2_predictions.csv"):
    st.error("Can't find data/processed/m2_predictions.csv. Run `python3 -m src.m2` first.")
    st.stop()

seasons, names, preds, cont = load_data()

# dropdown labels like "The Office (2005)"
names["label"] = names["name"] + " (" + names["start_year"].astype(str) + ")"
names = names.sort_values("label")
label_to_id = dict(zip(names["label"], names["series_id"]))
id_to_label = dict(zip(names["series_id"], names["label"]))
all_labels = list(names["label"])

# some shows that are fun to look at
examples = {
    "The Office": "tt0386676",
    "The Walking Dead": "tt1520211",
    "The Big Bang Theory": "tt0898266",
}
# shows from the error analysis where all the models missed badly (season to look at)
big_misses = {
    "Survivor (season 41)": "tt0239195",
    "Sex Education (season 4)": "tt7767422",
    "Project Runway (season 21)": "tt0437741",
}

if "show" not in st.session_state:
    st.session_state["show"] = id_to_label["tt0386676"]


# the buttons use these so the show changes before the dropdown is drawn
# (streamlit gives an error if you change it after)
def pick_show(label):
    st.session_state["show"] = label


def pick_random():
    st.session_state["show"] = random.choice(all_labels)

# ---------- sidebar ----------
st.sidebar.title("Pick a show")
st.sidebar.write("These are the " + str(len(all_labels)) + " shows the models never saw during "
                 "training (validation and test).")

st.sidebar.selectbox("Search for a show", all_labels, key="show")

st.sidebar.button("🎲 Random show", on_click=pick_random)

st.sidebar.write("**Try one of these:**")
for text, show_id in examples.items():
    st.sidebar.button(text, on_click=pick_show, args=(id_to_label[show_id],))

st.sidebar.write("**Big misses:**")
st.sidebar.caption("These are rare (only about 3% of guesses are off by more than 1 point), "
                   "but they're interesting. Move the slider to the season in brackets.")
for text, show_id in big_misses.items():
    st.sidebar.button(text, on_click=pick_show, args=(id_to_label[show_id],))

show_id = label_to_id[st.session_state["show"]]
show_seasons = seasons[seasons["series_id"] == show_id].sort_values("season")
show_preds = preds[preds["series_id"] == show_id].sort_values("target_season")

# ---------- main page ----------
st.title("📺 Predicting the next season's rating")
st.write("Each model looks at seasons 1 to N and guesses the IMDb rating of season N+1.")
st.write("- **M0**: just repeats last season's rating")
st.write("- **M1**: uses patterns in the past ratings (average, trend, change, min, max)")
st.write("- **M2**: M1 plus things known before the season airs (genre, plot, crew changes, "
         "episode count, gap since last season)")

st.header(st.session_state["show"])
st.caption("IMDb id: " + show_id + "  |  this show is in the " + show_preds["split"].iloc[0] + " set")

# chart: real ratings plus each model's guess
chart = show_seasons[["season", "mean_rating"]].rename(columns={"mean_rating": "Actual"})
guesses = show_preds[["target_season", "m0_prediction", "m1_prediction", "m2_prediction"]]
guesses.columns = ["season", "M0", "M1", "M2"]
chart = chart.merge(guesses, on="season", how="left")

# altair so the y axis doesn't start at 0 (otherwise all the lines look flat)
chart_long = chart.melt(id_vars="season", var_name="Line", value_name="Rating").dropna()
lines = alt.Chart(chart_long).mark_line(point=True).encode(
    x=alt.X("season:O", title="Season"),
    y=alt.Y("Rating:Q", scale=alt.Scale(zero=False), title="IMDb rating"),
    color=alt.Color("Line:N", title=""),
    tooltip=["season", "Line", alt.Tooltip("Rating:Q", format=".2f")],
)
st.altair_chart(lines, width="stretch")
st.caption("There are no predictions for seasons 1 and 2, since a model needs at least 2 past seasons. "
           "Some later seasons can also be missing (long-season shows and 2026 seasons were filtered out).")

# pick one season to look at closely
st.subheader("Look at one season")
target_options = list(show_preds["target_season"])
target = st.select_slider("Season to predict", options=target_options, value=target_options[-1])

row = show_preds[show_preds["target_season"] == target].iloc[0]
history = show_seasons[show_seasons["season"] < target]
history_text = ", ".join(str(round(r, 2)) for r in history["mean_rating"])
st.write("The models saw the ratings of seasons 1 to " + str(target - 1) + ": " + history_text)

actual = row["target_rating"]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Actual rating", round(actual, 2))
col2.metric("M0 guess", round(row["m0_prediction"], 2))
col2.caption("off by " + str(round(abs(row["m0_prediction"] - actual), 2)))
col3.metric("M1 guess", round(row["m1_prediction"], 2))
col3.caption("off by " + str(round(abs(row["m1_prediction"] - actual), 2)))
col4.metric("M2 guess", round(row["m2_prediction"], 2))
col4.caption("off by " + str(round(abs(row["m2_prediction"] - actual), 2)))

errors = {"M0": abs(row["m0_prediction"] - actual),
          "M1": abs(row["m1_prediction"] - actual),
          "M2": abs(row["m2_prediction"] - actual)}
best = min(errors, key=errors.get)
st.write("Closest model for season " + str(target) + ": **" + best + "**")
if min(errors.values()) > 1:
    st.warning("All three models are off by more than 1 point here. This usually means something "
               "changed about the show (new cast, reboot, long break) that past ratings can't show.")

# chance of another season
if cont is not None:
    st.subheader("Will it get another season?")
    st.write("From the continuation classifier (gradient boosting with ratings, genres and votes). "
             "For reference, about 85% of seasons in the test set got another season.")
    show_cont = cont[cont["series_id"] == show_id].sort_values("season")
    if len(show_cont) == 0:
        st.write("No continuation predictions for this show.")
    else:
        pick = st.select_slider("After season", options=list(show_cont["season"]),
                                value=list(show_cont["season"])[-1])
        c = show_cont[show_cont["season"] == pick].iloc[0]
        st.metric("Chance of another season after season " + str(pick), str(round(c["chance"] * 100)) + "%")
        if c["label"] == 1:
            st.write("What actually happened: it **did** get another season.")
        else:
            st.write("What actually happened: the show **ended** after this season.")

# full table
with st.expander("See all the numbers"):
    table = show_seasons[["season", "mean_rating", "n_episodes", "total_votes", "start_year"]].copy()
    table = table.merge(guesses, on="season", how="left")
    table.columns = ["Season", "Actual", "Episodes", "Votes", "Year", "M0", "M1", "M2"]
    st.dataframe(table.round(2), hide_index=True)

st.divider()
st.caption("Overall on the test set (average error in rating points): M0 0.268, M1 0.259, M2 0.258. "
           "M2's typical miss is 0.17 points, and 87% of its guesses are within 0.5 points. "
           "Data from IMDb and TVmaze.")
