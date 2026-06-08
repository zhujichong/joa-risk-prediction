# JOA Web Prediction Model Deployment Package

## 1. Offline HTML model

File: `offline_html_model/JOA_offline_web_model_EN.html`

How to use:
1. Double-click the HTML file to open it in a browser.
2. Enter the patient variables.
3. Click **Calculate Risk**.
4. All calculations are performed locally in the browser; no data are uploaded.

## 2. Online web model (Streamlit)

Folder: `online_streamlit_app/`

Run locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```

Deploy to Streamlit Community Cloud:
1. Create a new GitHub repository.
2. Upload all files in `online_streamlit_app/`:
   - `app.py`
   - `joa_knn_model_bundle.joblib`
   - `requirements.txt`
3. Log in to Streamlit Community Cloud.
4. Select the repository and set the main file path to `app.py`.
5. Click **Deploy**.

## 3. Model information

- Outcome: `Early_JOA_improvement_lt50`
- Positive class: early JOA improvement rate <50%
- Model: NeighborMethod / K-nearest neighbors
- n_neighbors: 35
- Weighting: distance
- Validation AUC: 0.931
- Validation Accuracy: 0.899
- Validation Sensitivity: 0.758
- Validation Specificity: 0.971

## 4. Important note

This web model is intended for research presentation and auxiliary risk stratification only. It should not be used as a substitute for clinical diagnosis, treatment decisions, or physician judgment. Before publication or clinical use, larger-scale, multicenter, prospective external validation is recommended.
