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
    print("FINANCIAL FRAUD DETECTION ANALYSIS")
    print("=" * 70)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Configuration: Random State = {config.RANDOM_STATE}")
    print("=" * 70)
    
    try:
        # Step 1: Load Data
        print("\n" + "=" * 70)
        print("STEP 1: DATA LOADING")
        print("=" * 70)
        
        # Load full dataset or sample for testing
        # Use sample_size=100000 for quick testing, None for full dataset
        df, quality_report = data_loader.load_and_prepare(sample_size=100000)
        
        # Step 2: Feature Engineering
        print("\n" + "=" * 70)
        print("STEP 2: FEATURE ENGINEERING")
        print("=" * 70)
        
        df_engineered = feature_engineering.engineer_features(df)
        
        # Step 3: Data Preprocessing
        print("\n" + "=" * 70)
        print("STEP 3: DATA PREPROCESSING")
        print("=" * 70)
        
        X_train, X_test, y_train, y_test, preprocessor = preprocessing.preprocess_pipeline(
            df_engineered, remove_outliers=False
        )
        
        # Step 4: Model Training
        print("\n" + "=" * 70)
        print("STEP 4: MODEL TRAINING AND EVALUATION")
        print("=" * 70)
        
        model_results = models.train_and_evaluate_models(
            X_train, X_test, y_train, y_test
        )
        
        # Step 5: Risk Scoring
        print("\n" + "=" * 70)
        print("STEP 5: RISK SCORING AND ANALYSIS")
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
            print("STEP 6: GENERATING VISUALIZATIONS")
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
            print("STEP 7: SAVING RESULTS")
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
        print("EXECUTION SUMMARY")
        print("=" * 70)
        print(f"✓ Processed {len(df):,} transactions")
        print(f"✓ Trained {len(model_results)} models")
        print(f"✓ Best Model Accuracy: {model_results['random_forest']['metrics']['accuracy']*100:.2f}%")
        print(f"✓ Flagged {len(flagged_only):,} suspicious transactions")
        print(f"✓ Results saved to: {config.RESULTS_DIR}")
        print("=" * 70)
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        print("\n✅ ANALYSIS COMPLETE!")
        
    except FileNotFoundError as e:
        print("\n" + "=" * 70)
        print("ERROR: Dataset Not Found")
        print("=" * 70)
        print(str(e))
        print("\nPlease download the dataset from:")
        print("https://www.kaggle.com/datasets/ealaxi/paysim1")
        print("\nAnd place 'PS_20174392719_1491204439457_log.csv' in the data/ directory")
        print("=" * 70)
        return 1
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("ERROR OCCURRED")
        print("=" * 70)
        print(f"Error: {str(e)}")
        print("=" * 70)
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
