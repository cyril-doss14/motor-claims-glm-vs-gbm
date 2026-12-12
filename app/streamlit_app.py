from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "app/data/models.joblib"


@st.cache_resource
def load():
    return joblib.load(BUNDLE)


def predict(bundle, profile):
    frame = pd.DataFrame([profile])
    tree_frame = frame.copy()
    for feature, levels in bundle["categories"].items():
        tree_frame[feature] = pd.Categorical(tree_frame[feature], categories=levels)
    # Use the fitted booster order because LightGBM consumes columns positionally.
    booster = bundle["lightgbm"].booster_
    return {"GLM": bundle["glm"].predict(frame)[0],
            "LightGBM": booster.predict(tree_frame[booster.feature_name()], num_threads=1)[0]}


st.set_page_config(page_title="Motor claim frequency", layout="wide")
st.title("Motor claim frequency")
st.caption("Annual claim frequency for the selected profile. Based on historical French motor policies.")
if not BUNDLE.exists():
    st.info("Run make run to generate the fitted model bundle.")
    st.stop()
bundle = load()
labels = {"VehAge": "Vehicle age", "DrivAge": "Driver age", "VehPower": "Vehicle power band",
          "BonusMalus": "Bonus–malus score", "Density": "Population density", "Area": "Area band",
          "VehBrand": "Vehicle brand code", "VehGas": "Fuel type", "Region": "Region code"}
with st.form("profile"):
    columns = st.columns(3)
    profile = {}
    for i, (key, (low, median, high)) in enumerate(bundle["ranges"].items()):
        profile[key] = columns[i % 3].number_input(labels[key], low, high, median, step=1.0)
    for i, (key, categories) in enumerate(bundle["categories"].items()):
        profile[key] = columns[i % 3].selectbox(labels[key], categories)
    st.form_submit_button("Calculate claim frequency")
base = predict(bundle, profile)
for column, (name, rate) in zip(st.columns(3), base.items()):
    column.metric(name, f"{rate:.3f} claims / year")
st.caption(f"Training-set mean: {bundle['mean_rate']:.3f} claims per exposure-year.")
st.subheader("What drives this prediction?")
feature = st.selectbox("Change one input", bundle["ranges"], format_func=labels.get)
low, median, high = bundle["ranges"][feature]
new_value = st.number_input(f"New {labels[feature].lower()}", low, high, min(high, profile[feature] + 5), step=1.0)
changed = predict(bundle, {**profile, feature: new_value})
st.bar_chart(pd.DataFrame({"Change in claims per year": {name: changed[name] - rate for name, rate in base.items()}}))
st.image(str(ROOT / "results/lift.png"), caption="Observed and predicted claim frequency by risk decile on the holdout.")
