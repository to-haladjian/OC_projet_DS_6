"""
Fast Feature Selection Module
Reduces features without dimensionality reduction techniques (PCA)
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')


def select_features_by_importance(
    X_train,
    y_train,
    n_features=200,
    method='lightgbm',
    random_state=42
):
    """
    Select top N features based on importance.

    Args:
        X_train: Training features
        y_train: Training labels
        n_features: Number of features to keep
        method: 'lightgbm' or 'mutual_info'
        random_state: Random state

    Returns:
        list of selected feature names
    """
    print(f"\n{'='*60}")
    print(f"Feature Selection: {method.upper()}")
    print(f"{'='*60}")
    print(f"Original features: {X_train.shape[1]}")
    print(f"Target features: {n_features}")

    if method == 'lightgbm':
        # Fast LightGBM model for feature importance
        print("Training LightGBM selector model...")
        selector = LGBMClassifier(
            n_estimators=100,
            num_leaves=31,
            max_depth=5,
            learning_rate=0.1,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
        selector.fit(X_train, y_train)
        importances = selector.feature_importances_

    elif method == 'mutual_info':
        # Mutual information feature selection
        print("Computing mutual information scores...")
        importances = mutual_info_classif(
            X_train,
            y_train,
            random_state=random_state,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    # Get top N features
    feature_names = X_train.columns if hasattr(X_train, 'columns') else np.arange(X_train.shape[1])
    top_indices = np.argsort(importances)[-n_features:]
    selected_features = feature_names[top_indices].tolist()

    # Print statistics
    print(f"Features selected: {len(selected_features)}")
    print(f"Reduction: {((1 - len(selected_features) / X_train.shape[1]) * 100):.1f}%")
    print(f"Top 5 features:")
    top_5_idx = np.argsort(importances)[-5:][::-1]
    for idx in top_5_idx:
        print(f"  {feature_names[idx]}: {importances[idx]:.4f}")
    print(f"{'='*60}\n")

    return selected_features


def select_features_by_correlation(
    X_train,
    y_train,
    correlation_threshold=0.01,
    keep_top_n=None
):
    """
    Select features based on correlation with target.

    Args:
        X_train: Training features (DataFrame)
        y_train: Training labels
        correlation_threshold: Minimum absolute correlation to keep
        keep_top_n: If set, keep top N features regardless of threshold

    Returns:
        list of selected feature names
    """
    print(f"\n{'='*60}")
    print(f"Feature Selection: Target Correlation")
    print(f"{'='*60}")
    print(f"Original features: {X_train.shape[1]}")
    print(f"Correlation threshold: {correlation_threshold}")

    # Compute correlation with target
    correlations = {}
    for col in X_train.columns:
        try:
            corr = np.corrcoef(
                X_train[col].fillna(X_train[col].median()),
                y_train
            )[0, 1]
            correlations[col] = abs(corr) if not np.isnan(corr) else 0
        except:
            correlations[col] = 0

    # Sort by correlation
    sorted_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)

    if keep_top_n:
        selected_features = [feat for feat, _ in sorted_features[:keep_top_n]]
    else:
        selected_features = [feat for feat, corr in sorted_features if corr >= correlation_threshold]

    print(f"Features selected: {len(selected_features)}")
    print(f"Reduction: {((1 - len(selected_features) / X_train.shape[1]) * 100):.1f}%")
    print(f"Top 5 features by target correlation:")
    for feat, corr in sorted_features[:5]:
        print(f"  {feat}: {corr:.4f}")
    print(f"{'='*60}\n")

    return selected_features


def apply_feature_selection(X_train, X_val, selected_features):
    """
    Apply feature selection to both train and validation sets.

    Args:
        X_train: Training features
        X_val: Validation features
        selected_features: List of features to keep

    Returns:
        X_train_selected, X_val_selected
    """
    if hasattr(X_train, 'columns'):
        X_train_selected = X_train[selected_features]
        X_val_selected = X_val[selected_features]
    else:
        # NumPy array
        feature_indices = [i for i, feat in enumerate(X_train.columns) if feat in selected_features]
        X_train_selected = X_train[:, feature_indices]
        X_val_selected = X_val[:, feature_indices]

    return X_train_selected, X_val_selected


# Example usage function
def quick_feature_selection_pipeline(
    X_train,
    y_train,
    X_val,
    target_features=200,
    method='lightgbm'
):
    """
    Complete feature selection pipeline.

    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        target_features: Number of features to select
        method: Selection method ('lightgbm', 'mutual_info', 'correlation')

    Returns:
        X_train_selected, X_val_selected, selected_features
    """
    if method in ['lightgbm', 'mutual_info']:
        selected_features = select_features_by_importance(
            X_train, y_train,
            n_features=target_features,
            method=method
        )
    elif method == 'correlation':
        selected_features = select_features_by_correlation(
            X_train, y_train,
            keep_top_n=target_features
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    X_train_selected, X_val_selected = apply_feature_selection(
        X_train, X_val, selected_features
    )

    return X_train_selected, X_val_selected, selected_features


if __name__ == "__main__":
    # Example with synthetic data
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(
        n_samples=10000,
        n_features=500,
        n_informative=50,
        n_redundant=100,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_df = pd.DataFrame(X_train, columns=[f'feature_{i}' for i in range(X.shape[1])])
    X_val_df = pd.DataFrame(X_val, columns=[f'feature_{i}' for i in range(X.shape[1])])

    # Test feature selection
    X_train_sel, X_val_sel, features = quick_feature_selection_pipeline(
        X_df, y_train, X_val_df,
        target_features=100,
        method='lightgbm'
    )

    print(f"Selected {len(features)} features")
    print(f"New shape: {X_train_sel.shape}")
