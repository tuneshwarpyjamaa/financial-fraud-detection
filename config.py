"""
Configuration file for Financial Fraud Detection project
"""

import os

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

# Dataset configuration
DATASET_FILENAME = 'PS_20174392719_1491204439457_log.csv'
DATASET_PATH = os.path.join(DATA_DIR, DATASET_FILENAME)

# Model configuration
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1

# Feature engineering parameters
HIGH_VALUE_THRESHOLD = 200000  # Threshold for high-value transactions
VELOCITY_WINDOW = 24  # Hours for velocity calculation

# Risk scoring thresholds
RISK_SCORE_THRESHOLDS = {
    'low': 0.3,
    'medium': 0.6,
    'high': 0.8,
    'critical': 0.95
}

# Model hyperparameters
RANDOM_FOREST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 20,
    'min_samples_split': 10,
    'min_samples_leaf': 4,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'class_weight': 'balanced',
    'verbose': 1
}

XGBOOST_PARAMS = {
    'n_estimators': 100,
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    'scale_pos_weight': 10,
    'verbosity': 1
}

# Output configuration
SAVE_MODELS = True
SAVE_RESULTS = True
GENERATE_PLOTS = True

# Plotting configuration
FIGURE_SIZE = (12, 8)
DPI = 300
PLOT_STYLE = 'seaborn-v0_8-darkgrid'

# Columns configuration
CATEGORICAL_FEATURES = ['type']
NUMERICAL_FEATURES = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 
                       'oldbalanceDest', 'newbalanceDest']
TARGET_COLUMN = 'isFraud'

# SQL configuration (for advanced users)
USE_SQL = False
SQL_CHUNK_SIZE = 100000

# Logging configuration
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

print(f"Configuration loaded successfully")
print(f"Base Directory: {BASE_DIR}")
print(f"Dataset Path: {DATASET_PATH}")
