
import pandas as pd
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import mean_squared_error
import numpy as np
import os

# Define paths to the datasets
input_dir = "./input"
train_file = os.path.join(input_dir, "train.csv")
test_file = os.path.join(input_dir, "test.csv")

# Load the datasets
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)


import pandas as pd
from sklearn.impute import KNNImputer

# Separate target variable from features in the training data
X = train_df.drop("median_house_value", axis=1)
y = train_df["median_house_value"]

# --- KNN Imputation for total_bedrooms ---

# Identify numerical columns for KNN Imputation.
# These columns will be used by KNNImputer to find neighbors for imputing 'total_bedrooms'.
# Ensure 'total_bedrooms' is in this list as it's the target for imputation.
# Other columns should be numerical and relevant.
numerical_cols_for_imputation = [
    'longitude', 'latitude', 'housing_median_age', 'total_rooms',
    'total_bedrooms', 'population', 'households', 'median_income'
]

# Filter the list to only include columns actually present in X and test_df
# This makes the code more robust if some columns are missing from the dataset.
actual_numerical_cols = [col for col in numerical_cols_for_imputation if col in X.columns]

# Initialize KNNImputer
# n_neighbors=5 is a common default and a reasonable starting point.
imputer = KNNImputer(n_neighbors=5)

# Apply KNN imputation.
# We fit the imputer on the training data's relevant numerical columns.
# Then, we transform both training and test data using this fitted imputer.
# This avoids data leakage from the test set.

# Create temporary dataframes containing only the numerical columns for imputation
# This protects against non-numeric columns that KNNImputer cannot handle.
X_impute_subset = X[actual_numerical_cols].copy()
test_impute_subset = test_df[actual_numerical_cols].copy()

# Fit and transform the training data subset
X_imputed_array = imputer.fit_transform(X_impute_subset)
# Convert the imputed array back to a DataFrame, preserving original index and column names
X_imputed_df = pd.DataFrame(X_imputed_array, columns=actual_numerical_cols, index=X.index)

# Transform the test data subset using the *already fitted* imputer
test_imputed_array = imputer.transform(test_impute_subset)
# Convert the imputed array back to a DataFrame, preserving original index and column names
test_imputed_df = pd.DataFrame(test_imputed_array, columns=actual_numerical_cols, index=test_df.index)

# Update the 'total_bedrooms' column in the original X and test_df DataFrames
X['total_bedrooms'] = X_imputed_df['total_bedrooms']
test_df['total_bedrooms'] = test_imputed_df['total_bedrooms']

# --- Feature Engineering ---
# Create new ratio-based features using the (now imputed) data

# For training data (X)
X['rooms_per_household'] = X['total_rooms'] / X['households']
X['population_per_household'] = X['population'] / X['households']
# Add a small epsilon to the denominator to prevent division by zero
X['bedrooms_per_room'] = X['total_bedrooms'] / X['total_rooms'].replace(0, 1e-6) 

# For test data (test_df)
test_df['rooms_per_household'] = test_df['total_rooms'] / test_df['households']
test_df['population_per_household'] = test_df['population'] / test_df['households']
# Add a small epsilon to the denominator to prevent division by zero
test_df['bedrooms_per_room'] = test_df['total_bedrooms'] / test_df['total_rooms'].replace(0, 1e-6) 


# For validation, split the training data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train the LightGBM Regressor model
# Objective 'regression' is suitable for RMSE evaluation
# Using parameters as suggested in the model description
model = lgb.LGBMRegressor(objective='regression', n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Make predictions on the validation set
y_pred_val = model.predict(X_val)

# Calculate Root Mean Squared Error (RMSE) for validation
rmse_val = np.sqrt(mean_squared_error(y_val, y_pred_val))
print(f'Final Validation Performance: {rmse_val}')

# Make predictions on the test set
test_predictions = model.predict(test_df)

# Create submission file as per the format
submission_df = pd.DataFrame({'median_house_value': test_predictions})

# Save the submission file
# The output directory is the current working directory for submission
output_dir = "./"
submission_file_path = os.path.join(output_dir, "submission.csv")
submission_df.to_csv(submission_file_path, index=False, header=True)
