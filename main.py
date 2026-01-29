"""
Main execution script for Financial Fraud Detection project
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import config
from src import data_loader
from src import preprocessing
from src import feature_engineering
from src import models
from src import risk_scoring
from src import utils

def main():
    """
    Main execution function for fraud detection pipeline.
    """
    print("=" * 70)
    print("STARTING FINANCIAL FRAUD DETECTION CHECK")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Settings: Random Seed (for consistent results) = {config.RANDOM_STATE}")
    print("=" * 70)
    
    try:
        # Step 1: Load Data
        print("\n" + "=" * 70)
        print("Step 1: Loading Data (Reading transaction records)")
        print("=" * 70)
        
        # Load full dataset or sample for testing
        # Use sample_size=100000 for quick testing, None for full dataset
        df, quality_report = data_loader.load_and_prepare(sample_size=100000)
        
        # Step 2: Feature Engineering
        print("\n" + "=" * 70)
        print("Step 2: Creating Features (Preparing data for analysis)")
        print("=" * 70)
        
        df_engineered = feature_engineering.engineer_features(df)
        
        # Step 3: Data Preprocessing
        print("\n" + "=" * 70)
        print("Step 3: Cleaning Data (Fixing and organizing information)")
        print("=" * 70)
        
        X_train, X_test, y_train, y_test, preprocessor = preprocessing.preprocess_pipeline(
            df_engineered, remove_outliers=False
        )

        # Save preprocessor for later use
        preprocessor.save_preprocessor()

        # Step 4: Model Training
        print("\n" + "=" * 70)
        print("Step 4: Training Models (Teaching computer to spot fraud)")
        print("=" * 70)
        
        model_results = models.train_and_evaluate_models(
            X_train, X_test, y_train, y_test
        )
        
        # Step 5: Risk Scoring
        print("\n" + "=" * 70)
        print("Step 5: Checking Risks (Finding suspicious transfers)")
        print("=" * 70)
        
        # Use the best performing model (typically Random Forest)
        best_model = model_results['random_forest']['model']
        
        # Analyze a sample of transactions for risk scoring
        sample_size = min(10000, len(df_engineered))
        df_sample = df_engineered.sample(n=sample_size, random_state=config.RANDOM_STATE)
        
        flagged_transactions = risk_scoring.analyze_suspicious_transactions(
            df_sample, best_model.model, preprocessor
        )
        
        # Step 6: Generate Visualizations
        if config.GENERATE_PLOTS:
            print("\n" + "=" * 70)
            print("Step 6: Making Charts (Creating pictures to show results)")
            print("=" * 70)
            
            os.makedirs(config.RESULTS_DIR, exist_ok=True)
            
            # Fraud distribution
            utils.plot_fraud_distribution(
                df, 
                save_path=os.path.join(config.RESULTS_DIR, 'fraud_distribution.png')
            )
            
            # Amount distribution
            utils.plot_amount_distribution(
                df,
                save_path=os.path.join(config.RESULTS_DIR, 'amount_distribution.png')
            )
            
            # Transaction types
            utils.plot_transaction_types(
                df,
                save_path=os.path.join(config.RESULTS_DIR, 'transaction_types.png')
            )
            
            # Confusion matrix
            y_pred = best_model.predict(X_test)
            utils.plot_confusion_matrix(
                y_test, y_pred,
                save_path=os.path.join(config.RESULTS_DIR, 'confusion_matrix.png')
            )
            
            # ROC curve
            y_pred_proba = best_model.predict_proba(X_test)
            utils.plot_roc_curve(
                y_test, y_pred_proba,
                save_path=os.path.join(config.RESULTS_DIR, 'roc_curve.png')
            )
            
            # Feature importance
            feature_importance = best_model.get_feature_importance(top_n=20)
            if feature_importance is not None:
                utils.plot_feature_importance(
                    feature_importance,
                    save_path=os.path.join(config.RESULTS_DIR, 'feature_importance.png')
                )
            
            # Risk distribution
            utils.plot_risk_distribution(
                flagged_transactions['risk_score'],
                save_path=os.path.join(config.RESULTS_DIR, 'risk_distribution.png')
            )
        
        # Step 7: Save Results
        if config.SAVE_RESULTS:
            print("\n" + "=" * 70)
            print("Step 7: Saving Results (Storing findings)")
            print("=" * 70)
            
            # Save flagged transactions
            flagged_only = flagged_transactions[flagged_transactions['flagged_for_review'] == 1]
            utils.save_results_to_csv(
                flagged_only.head(1000),  # Save top 1000 flagged
                'flagged_transactions.csv'
            )
            
            # Save feature importance
            if feature_importance is not None:
                utils.save_results_to_csv(
                    feature_importance,
                    'feature_importance.csv'
                )
            
            # Create summary report
            utils.create_summary_report(
                model_results,
                save_path=os.path.join(config.RESULTS_DIR, 'summary_report.txt')
            )
        
        # Final Summary
        print("\n" + "=" * 70)
        print("WHAT WE DID:")
        print("=" * 70)
        print(f"✓ We checked {len(df):,} money transfers")
        print(f"✓ We tested {len(model_results)} different ways to find fraud")
        print(f"✓ Best method was correct {model_results['random_forest']['metrics']['accuracy']*100:.2f}% of the time")
        print(f"✓ We marked {len(flagged_only):,} transfers as possibly fake")
        print(f"✓ Saved results in: {config.RESULTS_DIR}")
        print("=" * 70)
        print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        print("\n✅ CHECK FINISHED!")
        
    except FileNotFoundError as e:
        print("\n" + "=" * 70)
        print("PROBLEM: Data File Missing")
        print("=" * 70)
        print(str(e))
        print("\nTo fix this:")
        print("1. Go to: https://www.kaggle.com/datasets/ealaxi/paysim1")
        print("2. Download the file: PS_20174392719_1491204439457_log.csv")
        print("3. Put it in the 'data' folder")
        print("=" * 70)
        return 1
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("SORRY, SOMETHING WENT WRONG")
        print("=" * 70)
        print(f"Problem: {str(e)}")
        print("=" * 70)
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
