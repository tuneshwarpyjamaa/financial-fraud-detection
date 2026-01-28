"""
Machine Learning models for Fraud Detection
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier
import joblib
import os
from typing import Dict, Tuple, Any
import config

class FraudDetectionModel:
    """
    Fraud Detection Model wrapper for training and evaluation.
    """
    
    def __init__(self, model_type: str = 'random_forest'):
        """
        Initialize model.
        
        Parameters:
        -----------
        model_type : str
            Type of model ('random_forest', 'xgboost', 'logistic')
        """
        self.model_type = model_type
        self.model = None
        self.feature_importance = None
        self.metrics = {}
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the specified model type."""
        if self.model_type == 'random_forest':
            self.model = RandomForestClassifier(**config.RANDOM_FOREST_PARAMS)
        elif self.model_type == 'xgboost':
            self.model = XGBClassifier(**config.XGBOOST_PARAMS)
        elif self.model_type == 'logistic':
            self.model = LogisticRegression(
                random_state=config.RANDOM_STATE,
                max_iter=1000,
                class_weight='balanced'
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """
        Train the model.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        """
        print(f"\n=== Training {self.model_type.upper()} Model ===")
        print(f"Training samples: {len(X_train):,}")
        print(f"Fraud cases: {y_train.sum():,} ({y_train.mean()*100:.2f}%)")
        
        self.model.fit(X_train, y_train)
        
        # Extract feature importance
        if hasattr(self.model, 'feature_importances_'):
            self.feature_importance = pd.DataFrame({
                'feature': X_train.columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
        
        print("✓ Model training complete!")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        
        Returns:
        --------
        np.ndarray
            Predictions
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        
        Returns:
        --------
        np.ndarray
            Prediction probabilities
        """
        return self.model.predict_proba(X)[:, 1]
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluate model performance.
        
        Parameters:
        -----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        
        Returns:
        --------
        dict
            Dictionary of metrics
        """
        print(f"\n=== Evaluating {self.model_type.upper()} Model ===")
        
        # Make predictions
        y_pred = self.predict(X_test)
        y_pred_proba = self.predict_proba(X_test)
        
        # Calculate metrics
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        print("\n--- Performance Metrics ---")
        print(f"Accuracy:  {self.metrics['accuracy']:.4f} ({self.metrics['accuracy']*100:.2f}%)")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall:    {self.metrics['recall']:.4f}")
        print(f"F1-Score:  {self.metrics['f1_score']:.4f}")
        print(f"ROC-AUC:   {self.metrics['roc_auc']:.4f}")
        
        print("\n--- Confusion Matrix ---")
        print(f"True Negatives:  {cm[0][0]:,}")
        print(f"False Positives: {cm[0][1]:,}")
        print(f"False Negatives: {cm[1][0]:,}")
        print(f"True Positives:  {cm[1][1]:,}")
        
        print("\n--- Classification Report ---")
        print(classification_report(y_test, y_pred, target_names=['Legitimate', 'Fraud']))
        
        return self.metrics
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get top N most important features.
        
        Parameters:
        -----------
        top_n : int
            Number of top features to return
        
        Returns:
        --------
        pd.DataFrame
            Top features with importance scores
        """
        if self.feature_importance is None:
            print("Feature importance not available for this model.")
            return None
        
        return self.feature_importance.head(top_n)
    
    def save_model(self, filepath: str = None):
        """
        Save trained model to disk.
        
        Parameters:
        -----------
        filepath : str, optional
            Path to save model
        """
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, f'{self.model_type}_model.pkl')
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load trained model from disk.
        
        Parameters:
        -----------
        filepath : str
            Path to model file
        """
        self.model = joblib.load(filepath)
        print(f"✓ Model loaded from {filepath}")

class ModelEnsemble:
    """
    Ensemble of multiple models for improved predictions.
    """
    
    def __init__(self, model_types: list = None):
        """
        Initialize ensemble.
        
        Parameters:
        -----------
        model_types : list, optional
            List of model types to include
        """
        if model_types is None:
            model_types = ['random_forest', 'xgboost']
        
        self.models = {
            model_type: FraudDetectionModel(model_type)
            for model_type in model_types
        }
        self.weights = {model_type: 1.0 for model_type in model_types}
    
    def train_all(self, X_train: pd.DataFrame, y_train: pd.Series):
        """
        Train all models in ensemble.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        """
        print("\n=== Training Model Ensemble ===")
        for model_type, model in self.models.items():
            model.train(X_train, y_train)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict probabilities using weighted ensemble.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        
        Returns:
        --------
        np.ndarray
            Weighted prediction probabilities
        """
        predictions = []
        total_weight = sum(self.weights.values())
        
        for model_type, model in self.models.items():
            pred = model.predict_proba(X)
            weight = self.weights[model_type]
            predictions.append(pred * weight)
        
        return np.sum(predictions, axis=0) / total_weight
    
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """
        Make binary predictions.
        
        Parameters:
        -----------
        X : pd.DataFrame
            Features
        threshold : float
            Classification threshold
        
        Returns:
        --------
        np.ndarray
            Binary predictions
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

def train_and_evaluate_models(X_train: pd.DataFrame, X_test: pd.DataFrame,
                              y_train: pd.Series, y_test: pd.Series) -> Dict[str, Any]:
    """
    Train and evaluate multiple models.
    
    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    X_test : pd.DataFrame
        Test features
    y_train : pd.Series
        Training target
    y_test : pd.Series
        Test target
    
    Returns:
    --------
    dict
        Dictionary containing trained models and their metrics
    """
    results = {}
    
    # Train individual models
    model_types = ['random_forest', 'xgboost', 'logistic']
    
    for model_type in model_types:
        model = FraudDetectionModel(model_type)
        model.train(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        
        results[model_type] = {
            'model': model,
            'metrics': metrics
        }
        
        if config.SAVE_MODELS:
            model.save_model()
    
    return results

if __name__ == "__main__":
    print("Models module loaded successfully!")
