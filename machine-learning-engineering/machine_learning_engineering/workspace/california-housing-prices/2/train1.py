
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


# Separate target variable from features in the training data
# Drop 'total_bedrooms' as per the improvement plan
X = train_df.drop(["median_house_value", "total_bedrooms"], axis=1)
y = train_df["median_house_value"]

# Drop 'total_bedrooms' from the test set as per the improvement plan
test_df = test_df.drop("total_bedrooms", axis=1)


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
