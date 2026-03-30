import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

# Intel optimization must be patched before importing standard sklearn modules
from sklearnex import patch_sklearn
patch_sklearn()

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

def load_and_preprocess_data(file_path: str):
    """
    Load data and separate features from target.
    The 'Unnamed: 0' column is dropped as it represents row indices.
    """
    df = pd.read_csv(file_path)
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    
    # Target variable
    y = df["rental_price_per_day"]
    # Feature set
    X = df.drop(columns=["rental_price_per_day"])
    
    return train_test_split(X, y, test_size=0.2, random_state=42)

def build_pipeline() -> Pipeline:
    """
    Construct a preprocessing and modeling pipeline.
    Ensures that transformations are seamlessly applied during API inference.
    """
    # Define feature types
    numeric_features = ["mileage", "engine_power"]
    categorical_features = ["model_key", "fuel", "paint_color", "car_type"]
    boolean_features = [
        "private_parking_available", "has_gps", "has_air_conditioning",
        "automatic_car", "has_getaround_connect", "has_speed_regulator", "winter_tires"
    ]

    # Combine boolean and numeric for scaling (StandardScaler accepts booleans)
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    # Categorical transformer (handle unknown categories to prevent API crashes)
    categorical_transformer = Pipeline(steps=[
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
    ])

    # Assemble ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features + boolean_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Combine preprocessor with baseline Regressor
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100, 
            max_depth=10, 
            random_state=42, 
            n_jobs=-1
        ))
    ])
    
    return model

def main():
    """
    Main training execution function.
    Logs parameters and metrics via MLflow and saves the serialized pipeline.
    """
    data_path = "data/raw/get_around_pricing_project.csv"
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_and_preprocess_data(data_path)
    
    pipeline = build_pipeline()
    
    # Set up MLflow tracking
    mlflow.set_experiment("GetAround_Pricing_Optimization")
    
    with mlflow.start_run():
        print("Training model...")
        pipeline.fit(X_train, y_train)
        
        print("Evaluating model...")
        y_pred_train = pipeline.predict(X_train)
        y_pred_test = pipeline.predict(X_test)
        
        # Calculate metrics
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        mse_test = mean_squared_error(y_test, y_pred_test)
        
        print(f"Train R2 Score: {r2_train:.4f}")
        print(f"Test R2 Score: {r2_test:.4f}")
        
        # Log to MLflow
        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 10)
        
        mlflow.log_metric("r2_train", r2_train)
        mlflow.log_metric("r2_test", r2_test)
        mlflow.log_metric("mse_test", mse_test)
        
        # Save pipeline via joblib for API deployment
        model_path = os.path.join(model_dir, "pricing_model.joblib")
        joblib.dump(pipeline, model_path)
        print(f"Model successfully saved to {model_path}")
        
        # Log model object in MLflow
        mlflow.sklearn.log_model(pipeline, "model")

if __name__ == "__main__":
    main()