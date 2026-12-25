from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="World Development Measurement")

artifacts_folder = Path(__file__).resolve().parent / "artifacts"
model_path = artifacts_folder / "country_clustering_pipeline.joblib"
profiles_path = artifacts_folder / "country_profiles.csv"

st.title("World Development Measurement")

if not model_path.is_file() or not profiles_path.is_file():
    st.error(
        "Run the notebook cells that save the model and country profiles, "
        "then reload this page."
    )
    st.stop()

pipeline = joblib.load(model_path)
profiles = pd.read_csv(profiles_path, index_col="Country")

# Use the feature names and column order the pipeline learned.
model_inputs = profiles.loc[:, pipeline.feature_names_in_]
cluster_labels = pd.Series(
    pipeline.predict(model_inputs),
    index=profiles.index,
    name="Cluster",
)

country = st.selectbox("Select a country", sorted(profiles.index))
cluster = cluster_labels.loc[country]
cluster_size = int(cluster_labels.eq(cluster).sum())

st.metric("Assigned cluster", str(cluster))
st.write(f"Cluster {cluster} contains {cluster_size} countries, including {country}.")

st.subheader(f"Indicators for {country}")
country_indicators = profiles.loc[country].rename("Workbook summary")
st.dataframe(country_indicators.to_frame(), width="stretch")

st.caption(
    "Each indicator summarizes the available workbook observations for this country. "
    "The model fills missing indicators using the medians learned during training."
)