"""
Data preprocessing functions for Financial Fraud Detection
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple
import config
import os
import joblib

class DataPreprocessor:
    """
    Data preprocessing pipeline for fraud detection.
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with encoded categories
        """
        df = df.copy()
        
        for col in config.CATEGORICAL_FEATURES:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    df[col] = self.label_encoders[col].transform(df[col])
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with handled missing values
        """
        df = df.copy()
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            print(f"Handling {missing.sum()} missing values...")
            
            # Fill numerical columns with median
            num_cols = df.select_dtypes(include=[np.number]).columns
            for col in num_cols:
                if df[col].isnull().any():
                    df[col].fillna(df[col].median(), inplace=True)
            
            # Fill categorical columns with mode
            cat_cols = df.select_dtypes(include=['object']).columns
            for col in cat_cols:
                if df[col].isnull().any():
                    df[col].fillna(df[col].mode()[0], inplace=True)
        
        return df
    
    def remove_outliers(self, df: pd.DataFrame, columns: list = None, 
                       threshold: float = 3.0) -> pd.DataFrame:
        """
        Remove outliers using z-score method.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        columns : list, optional
            Columns to check for outliers
        threshold : float
            Z-score threshold
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with outliers removed
        """
        df = df.copy()
        
        if columns is None:
            columns = config.NUMERICAL_FEATURES
        
        initial_len = len(df)
        
        for col in columns:
            if col in df.columns:
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                df = df[z_scores < threshold]
        
        removed = initial_len - len(df)
        print(f"Removed {removed:,} outliers ({removed/initial_len*100:.2f}%)")
        
        return df
    
    def scale_features(self, X_train: pd.DataFrame, X_test: pd.DataFrame = None) -> Tuple:
        """
        Scale numerical features.
        
        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        X_test : pd.DataFrame, optional
            Test features
        
        Returns:
        --------
        tuple
            Scaled training and test features
        """
        num_features = [col for col in config.NUMERICAL_FEATURES if col in X_train.columns]
        
        # Fit and transform training data
        X_train_scaled = X_train.copy()
        X_train_scaled[num_features] = self.scaler.fit_transform(X_train[num_features])
        
        if X_test is not None:
            # Transform test data
            X_test_scaled = X_test.copy()
            X_test_scaled[num_features] = self.scaler.transform(X_test[num_features])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def prepare_features(self, df: pd.DataFrame, target_col: str = None) -> Tuple:
        """
        Prepare features and target for modeling.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_col : str, optional
            Target column name
        
        Returns:
        --------
        tuple
            Features (X) and target (y)
        """
        df = df.copy()
        
        if target_col is None:
            target_col = config.TARGET_COLUMN
        
        # Separate features and target
        if target_col in df.columns:
            X = df.drop(columns=[target_col])
            y = df[target_col]
        else:
            X = df
            y = None
        
        # Remove identifier columns that shouldn't be features
        id_cols = ['nameOrig', 'nameDest', 'isFlaggedFraud']
        X = X.drop(columns=[col for col in id_cols if col in X.columns])
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def split_data(self, X: pd.DataFrame, y: pd.Series,
                   test_size: float = None, random_state: int = None) -> Tuple:
        """
        Split data into training and testing sets.

        Parameters:
        -----------
        X : pd.DataFrame
            Features
        y : pd.Series
            Target
        test_size : float, optional
            Test set size
        random_state : int, optional
            Random state for reproducibility

        Returns:
        --------
        tuple
            X_train, X_test, y_train, y_test
        """
        if test_size is None:
            test_size = config.TEST_SIZE
        if random_state is None:
            random_state = config.RANDOM_STATE

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"\nData split:")
        print(f"Training set: {len(X_train):,} samples")
        print(f"Test set: {len(X_test):,} samples")
        print(f"Fraud rate in training: {y_train.mean()*100:.2f}%")
        print(f"Fraud rate in test: {y_test.mean()*100:.2f}%")

        return X_train, X_test, y_train, y_test

    def save_preprocessor(self, filepath: str = None):
        """
        Save preprocessor components (scaler and encoders).

        Parameters:
        -----------
        filepath : str, optional
            Path to save preprocessor
        """
        if filepath is None:
            filepath = os.path.join(config.MODELS_DIR, 'preprocessor.pkl')

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }, filepath)
        print(f"✓ Preprocessor saved to {filepath}")

    def load_preprocessor(self, filepath: str):
        """
        Load preprocessor components.

        Parameters:
        -----------
        filepath : str
            Path to preprocessor file
        """
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.feature_names = data['feature_names']
        print(f"✓ Preprocessor loaded from {filepath}")

def preprocess_pipeline(df: pd.DataFrame, remove_outliers: bool = False) -> Tuple:
    """
    Complete preprocessing pipeline.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataframe
    remove_outliers : bool
        Whether to remove outliers
    
    Returns:
    --------
    tuple
        Preprocessed train and test sets
    """
    print("\n=== Starting Preprocessing Pipeline ===")
    
    preprocessor = DataPreprocessor()
    
    # Handle missing values
    df = preprocessor.handle_missing_values(df)
    
    # Encode categorical variables
    df = preprocessor.encode_categorical(df)
    
    # Prepare features and target
    X, y = preprocessor.prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Scale features
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    print("\n✓ Preprocessing complete!")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor

if __name__ == "__main__":
    print("Preprocessing module loaded successfully!")
