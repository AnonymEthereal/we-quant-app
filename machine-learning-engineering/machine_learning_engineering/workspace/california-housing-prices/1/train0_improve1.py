
import sys
import subprocess
import os

# Function to install a package if it's not already installed
def install_package(package):
    try:
        __import__(package)
        print(f"{package} is already installed.")
    except ImportError:
        print(f"{package} not found. Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"{package} installed successfully.")
        except Exception as e:
            print(f"Error installing {package}: {e}")
            sys.exit(1) # Exit if essential package cannot be installed

# Install necessary packages
install_package('pandas')
install_package('numpy')
install_package('scikit-learn')
install_package('xgboost')

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Load the datasets
try:
    train_df = pd.read_csv("./input/train.csv")
    test_df = pd.read_csv("./input/test.csv")
except FileNotFoundError:
    print("Ensure train.csv and test.csv are in the './input' directory.")
    sys.exit(1)

# Separate target variable
X = train_df.drop("median_house_value", axis=1)
y = train_df["median_house_value"]


from sklearn.preprocessing import PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np

# Preprocessing for numerical features
# Using a pipeline for imputation, power transformation, and scaling
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('power_transformer', PowerTransformer(method='yeo-johnson')), # Added PowerTransformer
    ('scaler', StandardScaler())
])

# Identify numerical features
numerical_features = X.select_dtypes(include=np.number).columns

# Apply preprocessing to numerical features
X_processed = numerical_transformer.fit_transform(X[numerical_features])
test_processed = numerical_transformer.transform(test_df[numerical_features])

# Convert processed arrays back to DataFrame (optional, but good for consistency)
X_processed_df = pd.DataFrame(X_processed, columns=numerical_features, index=X.index)
test_processed_df = pd.DataFrame(test_processed, columns=numerical_features, index=test_df.index)


# XGBoost Model Parameters
# Optimized parameters for better performance
xgb_params = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'n_estimators': 2000, # Increased number of estimators
    'learning_rate': 0.01,
    'max_depth': 8, # Adjusted max_depth
    'subsample': 0.7, # Subsampling maintained
    'colsample_bytree': 0.7,
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'hist', # Use 'hist' for potentially faster training
    'early_stopping_rounds': 100 # Early stopping to prevent overfitting
}

# Cross-validation setup
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_predictions = np.zeros(X_processed_df.shape[0])
test_predictions = np.zeros(test_processed_df.shape[0])
models = []
val_rmse_scores = []

for fold, (train_index, val_index) in enumerate(kf.split(X_processed_df, y)):
    print(f"Fold {fold+1}")
    X_train, X_val = X_processed_df.iloc[train_index], X_processed_df.iloc[val_index]
    y_train, y_val = y.iloc[train_index], y.iloc[val_index]

    model = xgb.XGBRegressor(**xgb_params)
    model.fit(X_train, y_train,
              eval_set=[(X_val, y_val)],
              verbose=False) # Set to True for verbose output during training

    oof_preds_fold = model.predict(X_val)
    oof_predictions[val_index] = oof_preds_fold
    
    test_predictions_fold = model.predict(test_processed_df)
    test_predictions += test_predictions_fold / kf.n_splits
    
    fold_rmse = np.sqrt(mean_squared_error(y_val, oof_preds_fold))
    val_rmse_scores.append(fold_rmse)
    print(f"Fold {fold+1} RMSE: {fold_rmse}")
    models.append(model)

final_validation_rmse = np.sqrt(mean_squared_error(y, oof_predictions))
print(f"Final Validation Performance: {final_validation_rmse}")


# Create submission file
submission_df = pd.DataFrame({'median_house_value': test_predictions})
submission_df.to_csv("submission.csv", index=False, float_format='%.6f')

print("Submission file created successfully!")

