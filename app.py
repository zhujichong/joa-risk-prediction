# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from pathlib import Path

st.set_page_config(page_title="JOA Postoperative Improvement Prediction Model", page_icon="🦴", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).with_name("joa_knn_model_bundle.joblib"))

bundle = load_bundle()
preprocessor = bundle["preprocessor"]
model = bundle["model"]
meta = bundle["metadata"]
feature_order = bundle["feature_order"]

st.title("Risk Prediction Model for Poor Early Postoperative JOA Improvement")
st.caption("Outcome: Early JOA improvement rate <50%, corresponding to Early_JOA_improvement_lt50 = 1.")

with st.expander("Model information", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", "KNN / NeighborMethod")
    c2.metric("Validation AUC", f"{meta['validationAUC']:.3f}")
    c3.metric("Training cases", meta["trainingN"])
    c4.metric("Validation cases", meta["validationN"])
    st.write("This tool is intended for research and clinical risk-stratification support only. It cannot replace physician judgment. Please use units and variable coding consistent with the modeling dataset whenever possible.")

num_map = {x["name"]: x for x in meta["numeric"]}
cat_map = {x["name"]: x for x in meta["categorical"]}

group_order = ["Clinical characteristics", "Blood routine", "Biochemistry and organ function", "Operative variables", "Derived inflammatory/nutritional indices"]
groups = {g: [] for g in group_order}
for f in meta["features"]:
    groups.setdefault(f["group"], []).append(f)

values = {}
tabs = st.tabs(group_order)
for tab, group_name in zip(tabs, group_order):
    with tab:
        fields = groups.get(group_name, [])
        cols = st.columns(3)
        for i, f in enumerate(fields):
            with cols[i % 3]:
                name = f["name"]
                if f["type"] == "numeric":
                    m = num_map[name]
                    # no hard bounds to allow real-world values outside training percentiles
                    values[name] = st.number_input(
                        name,
                        value=float(m["median"]),
                        step=float(m["step"]),
                        format="%.4f" if m["decimals"] > 0 else "%.0f",
                    )
                else:
                    cm = cat_map[name]
                    default_index = cm["categories"].index(cm["default"]) if cm["default"] in cm["categories"] else 0
                    values[name] = st.selectbox(name, cm["categories"], index=default_index)

if st.button("Calculate Risk", type="primary", use_container_width=True):
    row = pd.DataFrame([{name: values[name] for name in feature_order}])
    x = preprocessor.transform(row)
    prob = float(model.predict_proba(x)[:, 1][0])
    st.subheader("Prediction Result")
    if prob < 0.30:
        st.success(f"Low risk: {prob:.1%}")
    elif prob < 0.60:
        st.warning(f"Moderate risk: {prob:.1%}")
    else:
        st.error(f"High risk: {prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))
    st.write("This probability represents the model-predicted risk of early JOA improvement rate <50%.")

    with st.expander("View Current Input Data"):
        st.dataframe(row, use_container_width=True)
else:
    st.info("Enter or confirm all variables, then click “Calculate Risk”.")
