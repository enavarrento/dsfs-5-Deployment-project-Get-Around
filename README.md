# 🚗 GetAround: Delay Analysis & Pricing Optimization

**Certification:** RNCP35288 - Bloc 5 (Deployment of Machine Learning Models)  
**Cohort:** DSFS-36 (Jedha School)

---

## 📖 Project Overview

GetAround is a platform that allows users to rent cars from private owners for short durations. This project addresses two critical business challenges through data science and machine learning:

1. **Delay Analysis (Product Management):** Late checkouts cause friction for subsequent renters. A data analysis pipeline and an interactive web dashboard were developed to evaluate the trade-off of implementing a minimum delay threshold between consecutive rentals. The dashboard visualizes the balance between preventing problematic overlaps and mitigating lost revenue.
2. **Pricing Optimization (Data Science):** A Machine Learning pipeline was built to suggest optimum daily rental prices to car owners. The model is deployed as a REST API, allowing the front-end to request price predictions based on specific car features.

This repository represents the Minimum Viable Product (MVP) deployment of both the dashboard and the machine learning API utilizing a microservices architecture on Hugging Face Spaces.

---

## 🌐 Live Deployments

The applications are containerized and deployed independently to ensure high availability and separation of concerns.

* **📊 Streamlit Dashboard:** https://enavarrento-dsfs-5-getaround-delay-dashboard.hf.space/
* **⚙️ FastAPI Documentation (/docs):** https://enavarrento-dsfs-5-getaround-pricing-api.hf.space/docs

---

## 📁 Repository Structure

The project strictly adheres to the following directory structure:

```plaintext
├── assets/              # Images, screenshots, exported files, and non-code deliverables
├── data/
│   └── raw/             # Original csv/xlsx files (e.g., get_around_delay_analysis.xlsx)
├── notebooks/           # Exploratory Data Analysis and experimentation .ipynb files
├── src/                 # Python scripts/modules (train.py, api.py, data_prep.py)
├── models/              # Saved serialized models (.joblib)
├── docs/                # Documentation, data dictionaries, API guides
├── app.py               # Streamlit application entry point
├── Dockerfile           # Docker configuration for the FastAPI deployment
├── README.md            # Project documentation
└── requirements.txt     # Python dependencies
```
---

## 🛠️ Local Environment Setup

To run the project locally, an Intel-optimized Python environment is recommended.

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_folder>
    ```

2.  **Create and activate the Conda environment:**
    ```bash
    conda create --name dsfs-base -c conda-forge -c intel python=3.12
    conda activate dsfs-base
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 🚀 Execution Instructions

### 1. Training the Machine Learning Model
The model training script utilizes `scikit-learn-intelex` for hardware optimization and `mlflow` for experiment tracking.
```bash
python src/train.py
```
*To view the MLflow UI, execute `mlflow ui` and navigate to `http://127.0.0.1:5000`.*

### 2. Launching the API Locally
The FastAPI application serves the serialized `.joblib` model.
```bash
uvicorn src.api:app --reload
```
*The API documentation will be available at `http://127.0.0.1:8000/docs`.*

### 3. Launching the Dashboard Locally
The Streamlit dashboard cross-references consecutive rentals to visualize threshold impacts.
```bash
streamlit run app.py
```

---

## 📡 API Usage & Integration

The `/predict` endpoint expects a POST request containing a JSON payload with a 2D array of 13 specific car features.

**Expected Feature Order:**
`[model_key, mileage, engine_power, fuel, paint_color, car_type, private_parking_available, has_gps, has_air_conditioning, automatic_car, has_getaround_connect, has_speed_regulator, winter_tires]`

### Request via cURL
```bash
curl -i -H "Content-Type: application/json" -X POST -d '{
  "input": [
    ["Citroën", 140411, 100, "diesel", "black", "convertible", true, true, false, false, true, true, true]
  ]
}' [https://enavarrento-dsfs-5-getaround-pricing-api.hf.space/predict](https://enavarrento-dsfs-5-getaround-pricing-api.hf.space/predict)
```

### Request via Python (Requests)
```python
import requests

url = "[https://enavarrento-dsfs-5-getaround-pricing-api.hf.space/predict](https://enavarrento-dsfs-5-getaround-pricing-api.hf.space/predict)"
payload = {
    "input": [
        ["Citroën", 140411, 100, "diesel", "black", "convertible", True, True, False, False, True, True, True]
    ]
}

response = requests.post(url, json=payload)
print(response.json())
```

---

## 🧰 Technical Stack
* **Data Manipulation:** Pandas, Numpy
* **Machine Learning:** Scikit-Learn (patched with `scikit-learn-intelex` for Intel architecture)
* **Experiment Tracking:** MLflow
* **Backend Framework:** FastAPI, Uvicorn, Pydantic
* **Frontend Framework:** Streamlit, Plotly
* **Deployment:** Docker, Hugging Face Spaces