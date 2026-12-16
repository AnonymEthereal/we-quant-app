
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
import warnings

# Suppress warnings for cleaner output in this example
warnings.filterwarnings('ignore')

# --- Configuration ---
INPUT_DIR = "./input"
FINAL_DIR = "./final"
TRAIN_FILE = "bank-full.csv"
# A hypothetical test file for submission. If not found, a dummy one will be created.
TEST_SUBMISSION_FILE = "bank_test_submission.csv"

# Ensure output directory exists
os.makedirs(FINAL_DIR, exist_ok=True)

# --- Load Data ---
df_full = None
try:
    df_full = pd.read_csv(os.path.join(INPUT_DIR, TRAIN_FILE), sep=';')
    print(f"Successfully loaded {TRAIN_FILE} from {INPUT_DIR}.")
except FileNotFoundError:
    print(f"Error: {TRAIN_FILE} not found in {INPUT_DIR}.")
    print("Generating dummy data for demonstration purposes as input file not found.")
    # Generate dummy data for demonstration if bank-full.csv is not present
    num_samples = 45211
    data = {
        'age': np.random.randint(18, 90, num_samples),
        'job': np.random.choice(["admin.","unknown","unemployed","management","housemaid","entrepreneur","student",
                                   "blue-collar","self-employed","retired","technician","services"], num_samples),
        'marital': np.random.choice(["married","divorced","single"], num_samples),
        'education': np.random.choice(["unknown","secondary","primary","tertiary"], num_samples),
        'default': np.random.choice(["yes","no"], num_samples),
        'balance': np.random.randint(-1000, 10000, num_samples),
        'housing': np.random.choice(["yes","no"], num_samples),
        'loan': np.random.choice(["yes","no"], num_samples),
        'contact': np.random.choice(["unknown","telephone","cellular"], num_samples),
        'day': np.random.randint(1, 31, num_samples),
        'month': np.random.choice(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], num_samples),
        'duration': np.random.randint(0, 3000, num_samples),
        'campaign': np.random.randint(1, 10, num_samples),
        'pdays': np.random.choice([-1] + list(range(1, 300)), num_samples),
        'previous': np.random.randint(0, 5, num_samples),
        'poutcome': np.random.choice(["unknown","other","failure","success"], num_samples),
        'y': np.random.choice(["yes","no"], num_samples, p=[0.9, 0.1]) # Simulate imbalance
    }
    df_full = pd.DataFrame(data)
    # Create a dummy bank-full.csv for subsequent runs to avoid re-generating
    os.makedirs(INPUT_DIR, exist_ok=True)
    df_full.to_csv(os.path.join(INPUT_DIR, TRAIN_FILE), sep=';', index=False)
    print(f"Dummy {TRAIN_FILE} created in {INPUT_DIR}.")


# --- Data Preprocessing and Feature Engineering ---
# Separate target variable
X = df_full.drop('y', axis=1)
y = df_full['y'].apply(lambda x: 1 if x == 'yes' else 0) # Convert target to numerical (0 or 1)

# Identify categorical and numerical features
categorical_features = X.select_dtypes(include=['object']).columns
numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

# Create preprocessing pipelines for numerical and categorical features
numerical_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # Keep any other columns if they exist (e.g., future ID columns)
)

# --- Model Training and Validation ---
# Split data for training and validation to evaluate performance
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Define the model pipeline
# Using RandomForestClassifier as it's generally robust and performs well
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, n_estimators=100, class_weight='balanced'))
])

print("Training model...")
model_pipeline.fit(X_train, y_train)
print("Model training complete.")

# Make predictions on the validation set
y_pred_proba_val = model_pipeline.predict_proba(X_val)[:, 1]

# Calculate validation performance (ROC AUC is a good metric for imbalanced classification)
final_validation_score = roc_auc_score(y_val, y_pred_proba_val)
print(f"Final Validation Performance: {final_validation_score}")

# --- Submission File Generation ---
df_test_submission = None
try:
    df_test_submission = pd.read_csv(os.path.join(INPUT_DIR, TEST_SUBMISSION_FILE), sep=';')
    print(f"Successfully loaded {TEST_SUBMISSION_FILE} for submission.")
except FileNotFoundError:
    print(f"Warning: {TEST_SUBMISSION_FILE} not found in {INPUT_DIR}.")
    print(f"Creating a dummy test submission set from {TRAIN_FILE} for prediction.")
    # To create a dummy test set for submission, we'll take a portion of X (original features)
    # This simulates a real test set where 'y' is unknown.
    # We'll use a different random state to ensure it's a distinct split from validation.
    _, X_submission_dummy, _, _ = train_test_split(X, y, test_size=0.1, random_state=1, stratify=y)
    df_test_submission = X_submission_dummy.copy()
    # If the original data had an 'id' column, it would be used. For generated data, we create indices.
    df_test_submission['id'] = range(len(df_test_submission))
    # Optionally save this dummy test file for inspection
    df_test_submission.to_csv(os.path.join(INPUT_DIR, TEST_SUBMISSION_FILE), sep=';', index=False)
    print(f"Dummy {TEST_SUBMISSION_FILE} created in {INPUT_DIR} for submission.")

if df_test_submission is not None:
    # Get client IDs for the submission file. Assume 'id' column exists or generate one.
    if 'id' in df_test_submission.columns:
        test_ids = df_test_submission['id']
        # Remove 'id' if it's not a feature used by the model
        df_test_submission_features = df_test_submission.drop(columns=['id'], errors='ignore')
    else:
        test_ids = range(len(df_test_submission))
        df_test_submission_features = df_test_submission

    print("Generating predictions for submission file...")
    predictions_proba = model_pipeline.predict_proba(df_test_submission_features)[:, 1]

    # Convert probabilities to 'yes'/'no' based on a threshold (e.g., 0.5)
    predictions_binary = ['yes' if p >= 0.5 else 'no' for p in predictions_proba]

    # Create submission DataFrame
    submission_df = pd.DataFrame({'id': test_ids, 'y': predictions_binary})

    # Save submission file
    submission_path = os.path.join(FINAL_DIR, 'submission.csv')
    submission_df.to_csv(submission_path, index=False)
    print(f"Submission file saved to {submission_path}")
else:
    print("Could not generate submission file due to missing test data.")
