# Databricks notebook source
# MAGIC %pip install category_encoders xgboost
# MAGIC
# MAGIC import mlflow
# MAGIC import mlflow.pyfunc
# MAGIC import pickle
# MAGIC import json
# MAGIC import pandas as pd
# MAGIC
# MAGIC # Step 1: Load model from registry using URI
# MAGIC model_name = "workspace.medexplain-ai.risk-evaluator-model"
# MAGIC model_version = 1
# MAGIC model_uri = f"models:/{model_name}/{model_version}"
# MAGIC
# MAGIC print(f"Loading model from: {model_uri}")
# MAGIC model = mlflow.pyfunc.load_model(model_uri)
# MAGIC print("✓ Model loaded successfully")
# MAGIC
# MAGIC # Step 2: Run a smoke test - predict on 3 sample inputs
# MAGIC print("\n--- Running Smoke Test ---")
# MAGIC
# MAGIC sample_data = pd.DataFrame([
# MAGIC     # Normal patient
# MAGIC     {
# MAGIC         "age": 45.0, "sex": 0.0, "cp": 1.0, "trestbps": 120.0,
# MAGIC         "chol": 180.0, "fbs": 0.0, "restecg": 0.0, "thalach": 150.0,
# MAGIC         "exang": 0.0, "oldpeak": 0.5, "slope": 1.0, "ca": 0.0, "thal": 2.0
# MAGIC     },
# MAGIC     # Moderate risk
# MAGIC     {
# MAGIC         "age": 55.0, "sex": 1.0, "cp": 2.0, "trestbps": 140.0,
# MAGIC         "chol": 240.0, "fbs": 1.0, "restecg": 1.0, "thalach": 130.0,
# MAGIC         "exang": 1.0, "oldpeak": 1.5, "slope": 2.0, "ca": 1.0, "thal": 3.0
# MAGIC     },
# MAGIC     # High risk
# MAGIC     {
# MAGIC         "age": 65.0, "sex": 1.0, "cp": 3.0, "trestbps": 160.0,
# MAGIC         "chol": 300.0, "fbs": 1.0, "restecg": 2.0, "thalach": 110.0,
# MAGIC         "exang": 1.0, "oldpeak": 3.5, "slope": 3.0, "ca": 3.0, "thal": 3.0
# MAGIC     }
# MAGIC ])
# MAGIC
# MAGIC print(f"Sample input shape: {sample_data.shape}")
# MAGIC predictions = model.predict(sample_data)
# MAGIC print(f"Predictions: {predictions}")
# MAGIC print(f"Output shape: {predictions.shape if hasattr(predictions, 'shape') else len(predictions)}")
# MAGIC print("✓ Smoke test passed")
# MAGIC
# MAGIC # Step 3: Save as pickle to DBFS Volumes
# MAGIC export_path = "/Volumes/workspace/medexplain-ai/medexplain/export/model_bundle.pkl"
# MAGIC print(f"\n--- Saving model to {export_path} ---")
# MAGIC with open(export_path, 'wb') as f:
# MAGIC     pickle.dump(model, f)
# MAGIC print("✓ Model saved as pickle")
# MAGIC
# MAGIC # Step 4: Save feature schema as JSON
# MAGIC feature_schema_path = "/Volumes/workspace/medexplain-ai/medexplain/export/feature_schema.json"
# MAGIC print(f"\n--- Saving feature schema to {feature_schema_path} ---")
# MAGIC
# MAGIC # Extract feature names from model metadata
# MAGIC try:
# MAGIC     model_info = mlflow.models.get_model_info(model_uri)
# MAGIC     if model_info.signature and model_info.signature.inputs:
# MAGIC         feature_names = [input.name for input in model_info.signature.inputs.inputs]
# MAGIC     else:
# MAGIC         feature_names = list(sample_data.columns)  # Fallback to sample data columns
# MAGIC except:
# MAGIC     feature_names = list(sample_data.columns)  # Fallback
# MAGIC
# MAGIC feature_schema = {
# MAGIC     "model_name": model_name,
# MAGIC     "model_version": model_version,
# MAGIC     "feature_names": feature_names,
# MAGIC     "num_features": len(feature_names)
# MAGIC }
# MAGIC
# MAGIC with open(feature_schema_path, 'w') as f:
# MAGIC     json.dump(feature_schema, f, indent=2)
# MAGIC print("✓ Feature schema saved")
# MAGIC print(f"Feature schema: {json.dumps(feature_schema, indent=2)}")
# MAGIC
# MAGIC # Step 5: Download instructions
# MAGIC print("\n" + "="*60)
# MAGIC print("📥 DOWNLOAD INSTRUCTIONS")
# MAGIC print("="*60)
# MAGIC print(f"Model pickle file: {export_path}")
# MAGIC print(f"Feature schema file: {feature_schema_path}")
# MAGIC print("\nTo download these files:")
# MAGIC print("1. Use Databricks CLI:")
# MAGIC print(f"   databricks fs cp dbfs:{export_path} ./model_bundle.pkl")
# MAGIC print(f"   databricks fs cp dbfs:{feature_schema_path} ./feature_schema.json")
# MAGIC print("\n2. Or download via Workspace UI:")
# MAGIC print("   - Navigate to Catalog > workspace > medexplain-ai > medexplain > export")
# MAGIC print("   - Click on the files to download")
# MAGIC print("="*60)

# COMMAND ----------

import xgboost as xgb
import mlflow
import joblib

# Load from registry
loaded_model = mlflow.pyfunc.load_model("models:/workspace.medexplain-ai.risk-evaluator-model@staging")


# Get the raw sklearn pipeline
pipeline = loaded_model.get_raw_model()

# Check the pipeline steps to find the XGBoost step
print(pipeline.steps)

# Replace 'classifier' with whatever name prints above
xgb_model = pipeline.named_steps['classifier']

# Save native XGBoost
xgb_model.save_model("/Volumes/workspace/medexplain-ai/medexplain/export/model.ubj")
print("Exported successfully")

print("Exported successfully")


joblib.dump(pipeline, "/Volumes/workspace/medexplain-ai/medexplain/export/model_pipeline.joblib")
print("Pipeline exported")