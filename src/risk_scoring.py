"""
Risk scoring system for transaction monitoring
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import config

class RiskScorer:
    """
    Risk scoring system for flagging suspicious transactions.
    """
    
    def __init__(self, model=None):
        """
        Initialize risk scorer.
        
        Parameters:
        -----------
        model : trained model, optional
            Trained fraud detection model
        """
        self.model = model
        self.risk_thresholds = config.RISK_SCORE_THRESHOLDS
    
    def calculate_rule_based_score(self, df: pd.DataFrame) -> pd.Series:
        """
        Calculate risk score based on business rules.

        Parameters:
        -----------
        df : pd.DataFrame
            Transaction dataframe

        Returns:
        --------
        pd.Series
            Risk scores (0-1)
        """
        risk_score = pd.Series(0.0, index=df.index, dtype=np.float32)
        
        # High value transaction (+0.3)
        if 'high_value_transaction' in df.columns:
            risk_score += df['high_value_transaction'] * 0.3
        
        # Balance inconsistency (+0.4)
        if 'balanceInconsistencyOrig' in df.columns:
            risk_score += df['balanceInconsistencyOrig'] * 0.4
        
        # Round amount (+0.1)
        if 'is_round_amount' in df.columns:
            risk_score += df['is_round_amount'] * 0.1
        
        # Night transaction (+0.15)
        if 'is_night_transaction' in df.columns:
            risk_score += df['is_night_transaction'] * 0.15
        
        # Full balance transfer (+0.25)
        if 'full_balance_transfer' in df.columns:
            risk_score += df['full_balance_transfer'] * 0.25
        
        # High risk transaction type (+0.2)
        if 'is_high_risk_type' in df.columns:
            risk_score += df['is_high_risk_type'] * 0.2
        
        # Normalize to 0-1 range
        risk_score = risk_score.clip(0, 1)
        
        return risk_score
    
    def calculate_model_based_score(self, X: pd.DataFrame) -> pd.Series:
        """
        Calculate risk score using ML model predictions.

        Parameters:
        -----------
        X : pd.DataFrame
            Features

        Returns:
        --------
        pd.Series
            Risk scores (0-1)
        """
        if self.model is None:
            raise ValueError("Model not provided for model-based scoring")

        # Get probability predictions for fraud class (assuming class 1 is fraud)
        proba = self.model.predict_proba(X)
        if proba.shape[1] != 2:
            raise ValueError(f"Model predict_proba returned shape {proba.shape}, expected (n, 2) for binary classification")
        risk_score = pd.Series(
            proba[:, 1],
            index=X.index,
            dtype=np.float32
        )

        return risk_score
    
    def calculate_hybrid_score(self, df: pd.DataFrame, X: pd.DataFrame, 
                               rule_weight: float = 0.3, model_weight: float = 0.7) -> pd.Series:
        """
        Calculate hybrid risk score combining rules and model.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Transaction dataframe with features
        X : pd.DataFrame
            Model input features
        rule_weight : float
            Weight for rule-based score
        model_weight : float
            Weight for model-based score
        
        Returns:
        --------
        pd.Series
            Hybrid risk scores (0-1)
        """
        # Calculate individual scores
        rule_score = self.calculate_rule_based_score(df)
        
        if self.model is not None:
            model_score = self.calculate_model_based_score(X)
            
            # Combine scores with weights
            hybrid_score = (rule_score * rule_weight + model_score * model_weight)
        else:
            hybrid_score = rule_score
        
        return hybrid_score
    
    def classify_risk_level(self, risk_scores: pd.Series) -> pd.Series:
        """
        Classify transactions into risk levels.
        
        Parameters:
        -----------
        risk_scores : pd.Series
            Risk scores
        
        Returns:
        --------
        pd.Series
            Risk level classifications
        """
        risk_levels = pd.Series('low', index=risk_scores.index)
        
        risk_levels[risk_scores >= self.risk_thresholds['medium']] = 'medium'
        risk_levels[risk_scores >= self.risk_thresholds['high']] = 'high'
        risk_levels[risk_scores >= self.risk_thresholds['critical']] = 'critical'
        
        return risk_levels
    
    def flag_suspicious_transactions(self, df: pd.DataFrame, X: pd.DataFrame = None,
                                    threshold: float = None) -> pd.DataFrame:
        """
        Flag suspicious transactions for investigation.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Transaction dataframe
        X : pd.DataFrame, optional
            Model input features
        threshold : float, optional
            Custom threshold for flagging
        
        Returns:
        --------
        pd.DataFrame
            Dataframe with risk scores and flags
        """
        if threshold is None:
            threshold = self.risk_thresholds['high']
        
        # Calculate risk scores
        if X is not None and self.model is not None:
            risk_scores = self.calculate_hybrid_score(df, X)
        else:
            risk_scores = self.calculate_rule_based_score(df)
        
        # Add scores to dataframe
        result_df = df.copy()
        result_df['risk_score'] = risk_scores
        result_df['risk_level'] = self.classify_risk_level(risk_scores)
        result_df['flagged_for_review'] = (risk_scores >= threshold).astype(int)
        
        return result_df
    
    def generate_investigation_report(self, flagged_transactions: pd.DataFrame) -> Dict:
        """
        Generate investigation report for flagged transactions.
        
        Parameters:
        -----------
        flagged_transactions : pd.DataFrame
            Flagged transactions
        
        Returns:
        --------
        dict
            Investigation report
        """
        report = {
            'total_flagged': len(flagged_transactions),
            'total_amount': flagged_transactions['amount'].sum(),
            'by_risk_level': flagged_transactions['risk_level'].value_counts().to_dict(),
            'by_transaction_type': flagged_transactions['type'].value_counts().to_dict(),
            'avg_risk_score': flagged_transactions['risk_score'].mean(),
            'high_value_count': flagged_transactions['high_value_transaction'].sum() if 'high_value_transaction' in flagged_transactions else 0,
        }
        
        return report
    
    def print_investigation_summary(self, report: Dict):
        """
        Print investigation summary.
        
        Parameters:
        -----------
        report : dict
            Investigation report
        """
        print("\n=== Investigation Summary ===")
        print(f"Total Flagged Transactions: {report['total_flagged']:,}")
        print(f"Total Amount at Risk: ${report['total_amount']:,.2f}")
        print(f"Average Risk Score: {report['avg_risk_score']:.3f}")
        print(f"High-Value Transactions: {report['high_value_count']:,}")
        
        print("\n--- Risk Level Distribution ---")
        for level, count in sorted(report['by_risk_level'].items(), 
                                   key=lambda x: ['low', 'medium', 'high', 'critical'].index(x[0])):
            print(f"{level.capitalize()}: {count:,}")
        
        print("\n--- Transaction Type Distribution ---")
        for trans_type, count in report['by_transaction_type'].items():
            print(f"{trans_type}: {count:,}")

def analyze_suspicious_transactions(df: pd.DataFrame, model=None,
                                   preprocessor=None, threshold: float = None) -> pd.DataFrame:
    """
    Main function to analyze and flag suspicious transactions.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Transaction dataframe
    model : trained model, optional
        Fraud detection model
    threshold : float, optional
        Custom threshold for flagging
    
    Returns:
    --------
    pd.DataFrame
        Analyzed transactions with risk scores
    """
    scorer = RiskScorer(model)
    
    print("\n=== Risk Scoring Analysis ===")
    
    # Prepare features for model if available
    if model is not None:
        X = df.drop(columns=['isFraud', 'nameOrig', 'nameDest', 'isFlaggedFraud'],
                    errors='ignore')
        # Preprocess X if preprocessor is provided
        if preprocessor is not None:
            X = preprocessor.encode_categorical(X)
            # Scale numerical features
            num_features = [col for col in config.NUMERICAL_FEATURES if col in X.columns]
            X[num_features] = preprocessor.scaler.transform(X[num_features])
        flagged_df = scorer.flag_suspicious_transactions(df, X, threshold)
    else:
        flagged_df = scorer.flag_suspicious_transactions(df, None, threshold)
    
    # Generate report for flagged transactions
    flagged_only = flagged_df[flagged_df['flagged_for_review'] == 1]
    report = scorer.generate_investigation_report(flagged_only)
    scorer.print_investigation_summary(report)
    
    return flagged_df

if __name__ == "__main__":
    print("Risk scoring module loaded successfully!")
