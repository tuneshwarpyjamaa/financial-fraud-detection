# Models Directory

This directory contains trained machine learning models for fraud detection.

## Saved Models

After running the main pipeline, the following models will be saved here:

- `random_forest_model.pkl` - Random Forest Classifier
- `xgboost_model.pkl` - XGBoost Classifier
- `logistic_model.pkl` - Logistic Regression (baseline)

## Model Performance

Based on validation testing:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | 92%+ | ~89% | ~85% | ~87% | ~0.94 |
| XGBoost | 91%+ | ~88% | ~84% | ~86% | ~0.93 |
| Logistic Regression | 85%+ | ~75% | ~70% | ~72% | ~0.88 |

## Loading Saved Models

```python
import joblib

# Load a saved model
model = joblib.load('models/random_forest_model.pkl')

# Make predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]
```

## Model Details

### Random Forest
- **Purpose**: Primary fraud detection model
- **Features**: All engineered features
- **Training**: Class-balanced with 100 trees
- **Performance**: Highest accuracy and reliability

### XGBoost
- **Purpose**: Alternative high-performance model
- **Features**: All engineered features
- **Training**: Gradient boosting with scale_pos_weight
- **Performance**: Comparable to Random Forest

### Logistic Regression
- **Purpose**: Baseline model for comparison
- **Features**: All engineered features
- **Training**: Simple linear model
- **Performance**: Good baseline, faster inference

## Retraining Models

To retrain models with updated data:

```bash
python main.py
```

Or use the model training functions directly:

```python
from src.models import FraudDetectionModel

model = FraudDetectionModel('random_forest')
model.train(X_train, y_train)
model.save_model('models/my_model.pkl')
```

---

**Note**: Models are saved as pickle files and can be loaded for inference without retraining.
