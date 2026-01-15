"""
Modeling Module
===============

Train, evaluate, and save credit risk prediction models.
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    precision_recall_curve
)
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not installed. Install with: pip install xgboost")


MODELS_DIR = Path(__file__).parent.parent / "models"


def prepare_data(
    df: pd.DataFrame,
    features: List[str],
    target: str = 'is_default',
    test_size: float = 0.2,
    time_based: bool = True,
    date_col: str = 'issue_d',
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare train/test split for modeling.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered data
    features : List[str]
        List of feature column names
    target : str
        Target column name
    test_size : float
        Proportion for test set
    time_based : bool
        Use time-based split if True
    date_col : str
        Date column for time-based split
    random_state : int
        Random seed

    Returns
    -------
    Tuple of X_train, X_test, y_train, y_test
    """
    # Ensure all feature columns exist
    available_features = [f for f in features if f in df.columns]
    missing = set(features) - set(available_features)
    if missing:
        print(f"Warning: Missing features: {missing}")

    X = df[available_features]
    y = df[target]

    if time_based and date_col in df.columns:
        # Sort by date and split
        df_sorted = df.sort_values(date_col)
        split_idx = int(len(df_sorted) * (1 - test_size))

        X_train = df_sorted[available_features].iloc[:split_idx]
        X_test = df_sorted[available_features].iloc[split_idx:]
        y_train = df_sorted[target].iloc[:split_idx]
        y_test = df_sorted[target].iloc[split_idx:]

        print(f"Time-based split:")
        print(f"  Train: {df_sorted[date_col].iloc[:split_idx].min()} to {df_sorted[date_col].iloc[:split_idx].max()}")
        print(f"  Test: {df_sorted[date_col].iloc[split_idx:].min()} to {df_sorted[date_col].iloc[split_idx:].max()}")
    else:
        # Stratified random split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
        print(f"Stratified random split: {1-test_size:.0%} train, {test_size:.0%} test")

    print(f"Train size: {len(X_train):,}, Test size: {len(X_test):,}")
    print(f"Train default rate: {y_train.mean():.2%}, Test default rate: {y_test.mean():.2%}")

    return X_train, X_test, y_train, y_test


def train_baseline_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Pipeline:
    """
    Train baseline logistic regression model.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target

    Returns
    -------
    Pipeline
        Trained model pipeline
    """
    print("\nTraining Baseline Model (Logistic Regression)...")

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('logreg', LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=random_state
        ))
    ])

    # Fill any remaining NaNs
    X_train_clean = X_train.fillna(0)

    pipeline.fit(X_train_clean, y_train)
    print("Baseline model trained successfully")

    return pipeline


def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune_hyperparams: bool = True,
    n_iter: int = 20,
    random_state: int = 42
) -> XGBClassifier:
    """
    Train XGBoost model with optional hyperparameter tuning.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    tune_hyperparams : bool
        Whether to run hyperparameter search
    n_iter : int
        Number of random search iterations
    random_state : int
        Random seed

    Returns
    -------
    XGBClassifier
        Trained model
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not installed")

    print("\nTraining XGBoost Model...")

    # Calculate class weight
    scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
    print(f"Class imbalance ratio: {scale_pos_weight:.2f}")

    # Fill NaNs
    X_train_clean = X_train.fillna(0)

    if tune_hyperparams:
        print(f"Running hyperparameter search ({n_iter} iterations)...")

        param_dist = {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 5, 6],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'min_child_weight': [1, 3, 5]
        }

        base_model = XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            eval_metric='auc',
            use_label_encoder=False
        )

        search = RandomizedSearchCV(
            base_model, param_dist,
            n_iter=n_iter,
            scoring='roc_auc',
            cv=3,
            random_state=random_state,
            n_jobs=-1,
            verbose=1
        )

        search.fit(X_train_clean, y_train)
        print(f"Best parameters: {search.best_params_}")
        print(f"Best CV AUC: {search.best_score_:.4f}")

        model = search.best_estimator_
    else:
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            eval_metric='auc',
            use_label_encoder=False
        )
        model.fit(X_train_clean, y_train)

    print("XGBoost model trained successfully")
    return model


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model"
) -> Dict:
    """
    Evaluate model and return metrics.

    Parameters
    ----------
    model : trained model
        Model with predict and predict_proba methods
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test target
    model_name : str
        Name for display

    Returns
    -------
    Dict
        Dictionary of evaluation metrics
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION: {model_name}")
    print('='*60)

    X_test_clean = X_test.fillna(0)

    # Predictions
    y_prob = model.predict_proba(X_test_clean)[:, 1]
    y_pred = model.predict(X_test_clean)

    # Metrics
    auc_roc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    print(f"\nAUC-ROC: {auc_roc:.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")

    print(f"\nClassification Report (default threshold=0.5):")
    print(classification_report(y_test, y_pred))

    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # Precision at different recall levels
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

    # Find precision at 50% recall
    idx_50 = np.argmin(np.abs(recall - 0.5))
    prec_at_50_recall = precision[idx_50] if idx_50 < len(precision) else 0

    print(f"\nPrecision at 50% Recall: {prec_at_50_recall:.4f}")

    return {
        'model_name': model_name,
        'auc_roc': auc_roc,
        'pr_auc': pr_auc,
        'precision_at_50_recall': prec_at_50_recall,
        'confusion_matrix': cm.tolist(),
        'test_size': len(y_test),
        'test_default_rate': y_test.mean()
    }


def get_feature_importance(
    model,
    feature_names: List[str]
) -> pd.DataFrame:
    """
    Extract feature importance from model.

    Parameters
    ----------
    model : trained model
        Model with feature_importances_ attribute
    feature_names : List[str]
        List of feature names

    Returns
    -------
    pd.DataFrame
        Feature importance sorted by importance
    """
    # Handle pipeline (logistic regression)
    if hasattr(model, 'named_steps'):
        if 'logreg' in model.named_steps:
            importance = np.abs(model.named_steps['logreg'].coef_[0])
        else:
            raise ValueError("Cannot extract importance from pipeline")
    # Handle XGBoost
    elif hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    else:
        raise ValueError("Model doesn't have feature_importances_")

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)

    return importance_df


def save_model(
    model,
    model_name: str,
    metrics: Dict,
    feature_names: List[str],
    models_dir: Optional[Path] = None
) -> str:
    """
    Save model and metadata.

    Parameters
    ----------
    model : trained model
        Model to save
    model_name : str
        Name for the model file
    metrics : Dict
        Evaluation metrics
    feature_names : List[str]
        List of feature names

    Returns
    -------
    str
        Path to saved model
    """
    if models_dir is None:
        models_dir = MODELS_DIR

    models_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = models_dir / f"{model_name}.joblib"
    joblib.dump(model, model_path)
    print(f"\nModel saved to: {model_path}")

    # Save metadata
    metadata = {
        'model_name': model_name,
        'features': feature_names,
        'metrics': metrics,
        'timestamp': datetime.now().isoformat(),
        'model_type': type(model).__name__
    }

    metadata_path = models_dir / "model_metadata.json"

    # Append to existing or create new
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            all_metadata = json.load(f)
    else:
        all_metadata = {}

    all_metadata[model_name] = metadata

    with open(metadata_path, 'w') as f:
        json.dump(all_metadata, f, indent=2)

    print(f"Metadata saved to: {metadata_path}")

    return str(model_path)


def load_model(model_name: str, models_dir: Optional[Path] = None):
    """
    Load saved model.

    Parameters
    ----------
    model_name : str
        Name of the model to load

    Returns
    -------
    Loaded model
    """
    if models_dir is None:
        models_dir = MODELS_DIR

    model_path = models_dir / f"{model_name}.joblib"
    return joblib.load(model_path)


if __name__ == "__main__":
    print("Modeling module loaded successfully")
    print(f"XGBoost available: {XGBOOST_AVAILABLE}")
