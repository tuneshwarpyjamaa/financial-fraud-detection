"""
Flask web application for Financial Fraud Detection
"""

from flask import Flask, request, jsonify, render_template, send_file
import pandas as pd
import numpy as np
import os
import sys
import joblib
import io

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import config
from src import preprocessing
from src import feature_engineering
from src import models

app = Flask(__name__)

# Global variables for model and preprocessor
model = None
preprocessor = None

def load_model_and_preprocessor():
    """Load the trained model and preprocessor."""
    global model, preprocessor

    if model is None:
        # Load Random Forest model (best performing)
        model_path = os.path.join(config.MODELS_DIR, 'random_forest_model.pkl')
        model = joblib.load(model_path)
        print(f"✓ Model loaded from {model_path}")

    if preprocessor is None:
        # Load preprocessor
        preprocessor_path = os.path.join(config.MODELS_DIR, 'preprocessor.pkl')
        preprocessor = preprocessing.DataPreprocessor()
        preprocessor.load_preprocessor(preprocessor_path)

@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Predict fraud for uploaded CSV file."""
    try:
        # Load model and preprocessor if not loaded
        load_model_and_preprocessor()

        # Check if file is uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'File must be CSV'}), 400

        # Read CSV
        df = pd.read_csv(file)

        # Required columns
        required_columns = ['step', 'type', 'amount', 'nameOrig', 'nameDest',
                           'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']

        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            return jsonify({'error': f'Missing required columns: {missing_columns}'}), 400

        # Feature engineering
        df_engineered = feature_engineering.engineer_features(df)

        # Preprocessing
        X, _ = preprocessor.prepare_features(df_engineered)
        X_encoded = preprocessor.encode_categorical(X)
        X_scaled = preprocessor.scale_features(X_encoded)

        # Predict
        fraud_proba = model.predict_proba(X_scaled)[:, 1]
        fraud_predictions = (fraud_proba >= 0.5).astype(int)

        # Add predictions to original dataframe
        df['fraud_probability'] = fraud_proba
        df['fraud_prediction'] = fraud_predictions

        # Risk levels
        def get_risk_level(proba):
            if proba < 0.3:
                return 'Low'
            elif proba < 0.6:
                return 'Medium'
            elif proba < 0.8:
                return 'High'
            else:
                return 'Critical'

        df['risk_level'] = [get_risk_level(p) for p in fraud_proba]

        # Summary statistics
        total_transactions = len(df)
        fraud_transactions = df['fraud_prediction'].sum()
        fraud_percentage = (fraud_transactions / total_transactions) * 100

        # Calculate total amounts
        total_amount = df['amount'].sum()
        fraud_amount = df[df['fraud_prediction'] == 1]['amount'].sum()
        legit_amount = df[df['fraud_prediction'] == 0]['amount'].sum()

        # Additional statistics
        avg_transaction_amount = df['amount'].mean()
        unique_orig_accounts = df['nameOrig'].nunique()
        unique_dest_accounts = df['nameDest'].nunique()
        most_frequent_type = df['type'].mode()[0] if not df['type'].empty else 'N/A'
        avg_fraud_probability = df['fraud_probability'].mean()

        # Get fraudulent transactions
        fraudulent_txns = df[df['fraud_prediction'] == 1].copy()

        # Convert to dict for JSON response
        results = {
            'summary': {
                'total_transactions': int(total_transactions),
                'fraud_transactions': int(fraud_transactions),
                'fraud_percentage': round(float(fraud_percentage), 2),
                'total_amount': round(float(total_amount), 2),
                'fraud_amount': round(float(fraud_amount), 2),
                'legit_amount': round(float(legit_amount), 2),
                'avg_transaction_amount': round(float(avg_transaction_amount), 2),
                'unique_orig_accounts': int(unique_orig_accounts),
                'unique_dest_accounts': int(unique_dest_accounts),
                'most_frequent_type': most_frequent_type,
                'avg_fraud_probability': round(float(avg_fraud_probability), 2)
            },
            'fraudulent_transactions': fraudulent_txns.to_dict('records')
        }

        return jsonify(results)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)