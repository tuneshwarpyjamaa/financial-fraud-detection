"""
Feature engineering for Financial Fraud Detection
"""

import pandas as pd
import numpy as np
from typing import List
import config

class FeatureEngineer:
    """
    Feature engineering pipeline for fraud detection.
    """
    
    def __init__(self):
        self.feature_names = []
    
    def create_balance_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create balance-related features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with new balance features
        """
        df = df.copy()
        
        # Balance change for origin account
        df['balanceChangeOrig'] = df['newbalanceOrig'] - df['oldbalanceOrg']
        
        # Balance change for destination account
        df['balanceChangeDest'] = df['newbalanceDest'] - df['oldbalanceDest']
        
        # Percentage change in balance
        df['balanceChangeOrigPct'] = np.where(
            df['oldbalanceOrg'] != 0,
            (df['balanceChangeOrig'] / df['oldbalanceOrg']) * 100,
            0
        )
        
        df['balanceChangeDestPct'] = np.where(
            df['oldbalanceDest'] != 0,
            (df['balanceChangeDest'] / df['oldbalanceDest']) * 100,
            0
        )
        
        # Balance inconsistency flags
        df['balanceInconsistencyOrig'] = (
            np.abs(df['balanceChangeOrig'] + df['amount']) > 0.01
        ).astype(int)
        
        df['balanceInconsistencyDest'] = (
            np.abs(df['balanceChangeDest'] - df['amount']) > 0.01
        ).astype(int)
        
        # Zero balance flags
        df['origZeroBalance'] = (df['oldbalanceOrg'] == 0).astype(int)
        df['destZeroBalance'] = (df['oldbalanceDest'] == 0).astype(int)
        
        return df
    
    def create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create amount-related features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with new amount features
        """
        df = df.copy()
        
        # Log transform of amount
        df['log_amount'] = np.log1p(df['amount'])
        
        # High value transaction flag
        df['high_value_transaction'] = (
            df['amount'] > config.HIGH_VALUE_THRESHOLD
        ).astype(int)
        
        # Round number flag (psychological pricing)
        df['is_round_amount'] = (df['amount'] % 10000 == 0).astype(int)
        
        # Amount to balance ratios
        df['amountToOrigBalanceRatio'] = np.where(
            df['oldbalanceOrg'] != 0,
            df['amount'] / df['oldbalanceOrg'],
            0
        )
        
        df['amountToDestBalanceRatio'] = np.where(
            df['oldbalanceDest'] != 0,
            df['amount'] / df['oldbalanceDest'],
            0
        )
        
        # Full balance transfer flag
        df['full_balance_transfer'] = (
            (df['amount'] == df['oldbalanceOrg']) & 
            (df['amount'] > 0)
        ).astype(int)
        
        return df
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create time-based features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with new time features
        """
        df = df.copy()
        
        # Time of day (hour)
        df['hour'] = df['step'] % 24
        
        # Day of month
        df['day'] = (df['step'] // 24) % 30
        
        # Week of month
        df['week'] = df['day'] // 7
        
        # Weekend flag (assuming week starts Monday)
        df['is_weekend'] = ((df['day'] % 7) >= 5).astype(int)
        
        # Night transaction flag (between 10 PM and 6 AM)
        df['is_night_transaction'] = (
            (df['hour'] >= 22) | (df['hour'] <= 6)
        ).astype(int)
        
        return df
    
    def create_transaction_type_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create transaction type features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with transaction type features
        """
        df = df.copy()
        
        # High-risk transaction types
        high_risk_types = ['TRANSFER', 'CASH_OUT']
        df['is_high_risk_type'] = df['type'].isin(high_risk_types).astype(int)
        
        return df
    
    def create_aggregated_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create aggregated features based on account history.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with aggregated features
        """
        df = df.copy()
        
        # Sort by step to ensure chronological order
        df = df.sort_values('step')
        
        # Transaction velocity (transactions per account per time window)
        # Note: This is a simplified version; full implementation would require
        # grouping by nameOrig/nameDest
        
        # Statistical features by transaction type
        type_stats = df.groupby('type')['amount'].transform('mean')
        df['amount_deviation_from_type_mean'] = df['amount'] - type_stats
        
        return df
    
    def create_risk_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create composite risk indicator features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with risk indicators
        """
        df = df.copy()
        
        # Multiple red flags indicator
        red_flags = [
            'high_value_transaction',
            'is_round_amount',
            'balanceInconsistencyOrig',
            'is_night_transaction',
            'full_balance_transfer'
        ]
        
        available_flags = [f for f in red_flags if f in df.columns]
        df['total_red_flags'] = df[available_flags].sum(axis=1)
        
        # High risk score (composite)
        df['composite_risk_score'] = (
            df['high_value_transaction'] * 2 +
            df['is_round_amount'] * 1 +
            df['balanceInconsistencyOrig'] * 3 +
            df['is_night_transaction'] * 1 +
            df['full_balance_transfer'] * 2
        )
        
        return df
    
    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with all engineered features
        """
        print("\n=== Feature Engineering ===")
        initial_features = len(df.columns)
        
        df = self.create_balance_features(df)
        print(f"✓ Created balance features")
        
        df = self.create_amount_features(df)
        print(f"✓ Created amount features")
        
        df = self.create_time_features(df)
        print(f"✓ Created time features")
        
        df = self.create_transaction_type_features(df)
        print(f"✓ Created transaction type features")
        
        df = self.create_aggregated_features(df)
        print(f"✓ Created aggregated features")
        
        df = self.create_risk_indicators(df)
        print(f"✓ Created risk indicators")
        
        final_features = len(df.columns)
        new_features = final_features - initial_features
        
        print(f"\nAdded {new_features} new features")
        print(f"Total features: {final_features}")
        
        return df
    
    def get_feature_importance_names(self) -> List[str]:
        """
        Get list of engineered feature names.
        
        Returns:
        --------
        list
            List of feature names
        """
        return self.feature_names

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main function to engineer features.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    
    Returns:
    --------
    pd.DataFrame
        Dataframe with engineered features
    """
    engineer = FeatureEngineer()
    df_engineered = engineer.engineer_all_features(df)
    
    return df_engineered

if __name__ == "__main__":
    print("Feature engineering module loaded successfully!")
