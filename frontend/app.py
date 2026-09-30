import json

import pandas as pd
import requests
import streamlit as st

API_URL = "http://localhost:8000/run"


st.set_page_config(page_title="Autonomous Data Agent", layout="wide")
st.title("Autonomous Data Agent")

uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.session_state["data"] = data.to_dict(orient="records")

if "data" in st.session_state:
    st.subheader("Preview")
    st.dataframe(pd.DataFrame(st.session_state["data"]).head())

    if st.button("Run Agent"):
        with st.spinner("Running analysis..."):
            response = requests.post(API_URL, json={"data": st.session_state["data"]})
            if response.status_code == 200:
                result = response.json()
                st.success("Agent completed successfully.")
                st.json(result)
            else:
                st.error(f"Request failed: {response.status_code} - {response.text}")
