# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "5"
# ///
import mlflow

# Start MLflow experiment
mlflow.set_experiment("/Users/sairoot.2024@gmail.com/medexplain-health-risk")

# COMMAND ----------

# Load CSV file
df = spark.read.csv(
    "/Volumes/workspace/medexplain-ai/medexplain/processed/heart_disease_processed.csv",
    header=True,
    inferSchema=True
)

# Display the first few rows
display(df)

# COMMAND ----------

# Start an MLflow run using context manager
with mlflow.start_run():
    # Log parameters
    mlflow.log_param("param_name", "param_value")
    
    # Log metrics
    mlflow.log_metric("metric_name", 0.95)
    
    # Your training/evaluation code here
    # ...
    
    print("MLflow run completed")

# COMMAND ----------

# MAGIC %pip install xgboost category_encoders
# MAGIC from sklearn.model_selection import train_test_split
# MAGIC from sklearn.preprocessing import StandardScaler
# MAGIC from sklearn.compose import ColumnTransformer
# MAGIC from sklearn.pipeline import Pipeline
# MAGIC from sklearn.impute import SimpleImputer
# MAGIC import xgboost as xgb
# MAGIC import mlflow
# MAGIC import mlflow.xgboost
# MAGIC from mlflow.models import infer_signature
# MAGIC import matplotlib.pyplot as plt
# MAGIC import seaborn as sns
# MAGIC from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
# MAGIC import numpy as np
# MAGIC
# MAGIC # Convert Spark DataFrame to pandas for scikit-learn/XGBoost
# MAGIC df_pandas = df.toPandas()
# MAGIC
# MAGIC # Define features and target
# MAGIC # Adjust 'target' to your actual target column name
# MAGIC target_column = 'target'
# MAGIC X = df_pandas.drop(columns=[target_column])
# MAGIC y = df_pandas[target_column]
# MAGIC
# MAGIC # Identify numeric and categorical columns
# MAGIC numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
# MAGIC categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
# MAGIC
# MAGIC # Create preprocessing pipelines
# MAGIC numeric_transformer = Pipeline(steps=[
# MAGIC     ('imputer', SimpleImputer(strategy='mean')),
# MAGIC     ('scaler', StandardScaler())
# MAGIC ])
# MAGIC
# MAGIC from category_encoders import OneHotEncoder
# MAGIC categorical_transformer = Pipeline(steps=[
# MAGIC     ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
# MAGIC     ('onehot', OneHotEncoder(use_cat_names=True))
# MAGIC ])
# MAGIC
# MAGIC # Combine preprocessing steps
# MAGIC preprocessor = ColumnTransformer(
# MAGIC     transformers=[
# MAGIC         ('num', numeric_transformer, numeric_features),
# MAGIC         ('cat', categorical_transformer, categorical_features)
# MAGIC     ])
# MAGIC
# MAGIC # Split data (80/20 train/test)
# MAGIC X_train, X_test, y_train, y_test = train_test_split(
# MAGIC     X, y, test_size=0.2, random_state=42, stratify=y
# MAGIC )
# MAGIC
# MAGIC # Create pipeline with preprocessing and XGBoost
# MAGIC model = Pipeline(steps=[
# MAGIC     ('preprocessor', preprocessor),
# MAGIC     ('classifier', xgb.XGBClassifier(
# MAGIC         n_estimators=100,
# MAGIC         max_depth=6,
# MAGIC         learning_rate=0.1,
# MAGIC         random_state=42,
# MAGIC         eval_metric='logloss'
# MAGIC     ))
# MAGIC ])
# MAGIC
# MAGIC # Train model with MLflow tracking
# MAGIC with mlflow.start_run():
# MAGIC     # Log parameters
# MAGIC     mlflow.log_param("model_type", "XGBClassifier")
# MAGIC     mlflow.log_param("n_estimators", 100)
# MAGIC     mlflow.log_param("max_depth", 6)
# MAGIC     mlflow.log_param("learning_rate", 0.1)
# MAGIC     
# MAGIC     # Fit the model
# MAGIC     model.fit(X_train, y_train)
# MAGIC     
# MAGIC     # Predictions
# MAGIC     y_pred_train = model.predict(X_train)
# MAGIC     y_pred_test = model.predict(X_test)
# MAGIC     y_pred_proba_test = model.predict_proba(X_test)
# MAGIC     
# MAGIC     train_accuracy = accuracy_score(y_train, y_pred_train)
# MAGIC     test_accuracy = accuracy_score(y_test, y_pred_test)
# MAGIC     test_precision = precision_score(y_test, y_pred_test, average='weighted')
# MAGIC     test_recall = recall_score(y_test, y_pred_test, average='weighted')
# MAGIC     test_f1 = f1_score(y_test, y_pred_test, average='weighted')
# MAGIC     
# MAGIC     # Log metrics
# MAGIC     mlflow.log_metric("train_accuracy", train_accuracy)
# MAGIC     mlflow.log_metric("test_accuracy", test_accuracy)
# MAGIC     mlflow.log_metric("test_precision", test_precision)
# MAGIC     mlflow.log_metric("test_recall", test_recall)
# MAGIC     mlflow.log_metric("test_f1", test_f1)
# MAGIC     
# MAGIC     # Create signature and log model
# MAGIC     signature_input = X_train.head(100)
# MAGIC     signature = infer_signature(signature_input, model.predict(signature_input))
# MAGIC     
# MAGIC     # Calculate AUC-ROC (handle binary and multiclass)
# MAGIC     if len(np.unique(y_test)) == 2:
# MAGIC         # Binary classification
# MAGIC         test_auc_roc = roc_auc_score(y_test, y_pred_proba_test[:, 1])
# MAGIC     else:
# MAGIC         # Multiclass classification
# MAGIC         test_auc_roc = roc_auc_score(y_test, y_pred_proba_test, multi_class='ovr', average='weighted')
# MAGIC     
# MAGIC     # Log all metrics
# MAGIC     mlflow.log_metric("test_auc_roc", test_auc_roc)
# MAGIC     
# MAGIC     print(f"Test Accuracy: {test_accuracy:.4f}")
# MAGIC     print(f"Test F1 Score: {test_f1:.4f}")
# MAGIC     print(f"Test AUC-ROC: {test_auc_roc:.4f}")
# MAGIC     
# MAGIC     # Log feature importance plot
# MAGIC     fig, ax = plt.subplots(figsize=(10, 8))
# MAGIC     
# MAGIC     # Get feature importance from the XGBoost classifier in the pipeline
# MAGIC     xgb_model = model.named_steps['classifier']
# MAGIC     feature_importance = xgb_model.feature_importances_
# MAGIC     
# MAGIC     # Get feature names after preprocessing
# MAGIC     preprocessor = model.named_steps['preprocessor']
# MAGIC     
# MAGIC     # Get feature names from the preprocessor
# MAGIC     try:
# MAGIC         if hasattr(preprocessor, 'get_feature_names_out'):
# MAGIC             feature_names = preprocessor.get_feature_names_out()
# MAGIC         else:
# MAGIC             feature_names = [f"feature_{i}" for i in range(len(feature_importance))]
# MAGIC     except:
# MAGIC         feature_names = [f"feature_{i}" for i in range(len(feature_importance))]
# MAGIC     
# MAGIC     # Sort by importance
# MAGIC     indices = np.argsort(feature_importance)[::-1][:20]  # Top 20 features
# MAGIC     
# MAGIC     ax.barh(range(len(indices)), feature_importance[indices])
# MAGIC     ax.set_yticks(range(len(indices)))
# MAGIC     ax.set_yticklabels([feature_names[i] for i in indices])
# MAGIC     ax.set_xlabel('Feature Importance')
# MAGIC     ax.set_title('Top 20 Feature Importances')
# MAGIC     ax.invert_yaxis()
# MAGIC     plt.tight_layout()
# MAGIC     
# MAGIC     # Save and log feature importance plot
# MAGIC     feature_importance_path = "/tmp/feature_importance.png"
# MAGIC     plt.savefig(feature_importance_path)
# MAGIC     mlflow.log_artifact(feature_importance_path, "plots")
# MAGIC     plt.close()
# MAGIC     
# MAGIC     # Log confusion matrix
# MAGIC     fig, ax = plt.subplots(figsize=(8, 6))
# MAGIC     cm = confusion_matrix(y_test, y_pred_test)
# MAGIC     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
# MAGIC     ax.set_xlabel('Predicted Label')
# MAGIC     ax.set_ylabel('True Label')
# MAGIC     ax.set_title('Confusion Matrix')
# MAGIC     plt.tight_layout()
# MAGIC     
# MAGIC     # Save and log confusion matrix
# MAGIC     confusion_matrix_path = "/tmp/confusion_matrix.png"
# MAGIC     plt.savefig(confusion_matrix_path)
# MAGIC     mlflow.log_artifact(confusion_matrix_path, "plots")
# MAGIC     plt.close()
# MAGIC     
# MAGIC     # Log the model with signature and input example
# MAGIC     signature_input = X_test.head(100)
# MAGIC     signature = infer_signature(signature_input, model.predict(signature_input))
# MAGIC     
# MAGIC     model_info = mlflow.sklearn.log_model(
# MAGIC         model,
# MAGIC         name="model",
# MAGIC         signature=signature,
# MAGIC         input_example=X_test.head(3)
# MAGIC     )
# MAGIC     
# MAGIC     print(f"Train Accuracy: {train_accuracy:.4f}")
# MAGIC     print(f"Test Accuracy: {test_accuracy:.4f}")
# MAGIC     print(f"Test Precision: {test_precision:.4f}")
# MAGIC     print(f"Test Recall: {test_recall:.4f}")
# MAGIC     print(f"Test F1 Score: {test_f1:.4f}")
# MAGIC     print(f"Artifacts logged: feature_importance.png, confusion_matrix.png")
# MAGIC     print(f"\nModel logged at: {model_info.model_uri}")