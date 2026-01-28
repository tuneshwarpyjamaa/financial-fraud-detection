"""
Data loading utilities for Financial Fraud Detection
"""

import pandas as pd
import numpy as np
import os
from typing import Tuple, Optional
import config

def load_paysim_data(filepath: Optional[str] = None, sample_size: Optional[int] = None) -> pd.DataFrame:
    """
    Load the PaySim dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str, optional
        Path to the dataset file. If None, uses config.DATASET_PATH
    sample_size : int, optional
        Number of rows to sample. If None, loads entire dataset
    
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    if filepath is None:
        filepath = config.DATASET_PATH
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}\n"
            f"Please download from: https://www.kaggle.com/datasets/ealaxi/paysim1\n"
            f"And place it in the data/ directory"
        )
    
    print(f"Loading dataset from {filepath}...")
    
    # Load data
    if sample_size:
        df = pd.read_csv(filepath, nrows=sample_size)
        print(f"Loaded sample of {len(df):,} transactions")
    else:
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df):,} transactions")
    
    # Display basic info
    print(f"\nDataset shape: {df.shape}")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\nFraud cases: {df['isFraud'].sum():,} ({df['isFraud'].mean()*100:.2f}%)")
    
    return df

def check_data_quality(df: pd.DataFrame) -> dict:
    """
    Check data quality and return statistics.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    
    Returns:
    --------
    dict
        Dictionary containing quality metrics
    """
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().to_dict(),
        'duplicates': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict(),
        'fraud_rate': df['isFraud'].mean() if 'isFraud' in df.columns else None
    }
    
    print("\n=== Data Quality Report ===")
    print(f"Total Rows: {quality_report['total_rows']:,}")
    print(f"Total Columns: {quality_report['total_columns']}")
    print(f"Duplicate Rows: {quality_report['duplicates']:,}")
    print(f"\nMissing Values:")
    for col, count in quality_report['missing_values'].items():
        if count > 0:
            print(f"  {col}: {count:,} ({count/len(df)*100:.2f}%)")
    
    if sum(quality_report['missing_values'].values()) == 0:
        print("  No missing values found ✓")
    
    return quality_report

def get_transaction_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Get summary statistics by transaction type.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Transaction dataframe
    
    Returns:
    --------
    pd.DataFrame
        Summary statistics
    """
    summary = df.groupby('type').agg({
        'step': 'count',
        'amount': ['mean', 'median', 'max'],
        'isFraud': ['sum', 'mean']
    }).round(2)
    
    summary.columns = ['Count', 'Mean_Amount', 'Median_Amount', 'Max_Amount', 
                       'Fraud_Count', 'Fraud_Rate']
    
    print("\n=== Transaction Summary by Type ===")
    print(summary)
    
    return summary

def load_and_prepare(filepath: Optional[str] = None, 
                     sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, dict]:
    """
    Load data and perform initial preparation.
    
    Parameters:
    -----------
    filepath : str, optional
        Path to dataset
    sample_size : int, optional
        Sample size for quick testing
    
    Returns:
    --------
    tuple
        (prepared dataframe, quality report dictionary)
    """
    # Load data
    df = load_paysim_data(filepath, sample_size)
    
    # Check quality
    quality_report = check_data_quality(df)
    
    # Get summary
    _ = get_transaction_summary(df)
    
    return df, quality_report

if __name__ == "__main__":
    # Test data loading
    print("Testing data loader...")
    try:
        df, report = load_and_prepare(sample_size=100000)
        print("\n✓ Data loader test successful!")
    except FileNotFoundError as e:
        print(f"\n✗ {e}")
