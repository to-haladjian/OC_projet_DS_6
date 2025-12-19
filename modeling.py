import optuna
import mlflow

import numpy as np
import pandas as pd
import gc
from functools import partial
from datetime import datetime
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, accuracy_score, precision_score, recall_score


from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from imblearn.over_sampling import SMOTE

import joblib

from preprocessing import PreprocessingConfig, preprocess_full_pipeline, timer
from feature_validation import FeatureValidationConfig

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)


############################################################
#                       Cost functions                     #
############################################################

def compute_cost(y_true, y_pred, fn_cost=10, fp_cost=1):
    '''Compute total cost given true labels and predicted labels.'''
    FP = ((y_pred == 1) & (y_true == 0)).sum()
    FN = ((y_pred == 0) & (y_true == 1)).sum()
    return fn_cost * FN + fp_cost * FP


def find_optimal_threshold(y_true, y_proba, fn_cost=10, fp_cost=1, n_steps=200):
    '''Find the optimal threshold that minimizes the cost.'''
    thresholds = np.linspace(0, 1, n_steps)
    best_t = 0.5
    best_cost = np.inf

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        cost = compute_cost(y_true, y_pred, fn_cost, fp_cost)

        if cost < best_cost:
            best_cost = cost
            best_t = t

    return best_t, best_cost


############################################################
#            Mlflow logging dataclass helpers              #
############################################################

from dataclasses import dataclass, asdict
 
@dataclass
class ModelConfig:
    """Configuration for model training."""
    model_name: str
    n_trials: int = 100
    n_cv_splits: int = 5
    validation_split: float = 0.2
    fn_cost: int = 10
    fp_cost: int = 1
    random_state: int = 42
    use_pruning: bool = True # Whether to use Optuna's pruning feature

    # Feature selection options
    use_feature_selection: bool = False
    n_features_to_select: int = 200
    feature_selection_method: str = "lightgbm"  # 'lightgbm', 'mutual_info', or 'correlation'

    def to_dict(self):
        return asdict(self)

@dataclass
class ModelMetrics:
    """Container for all model metrics."""
    # CV metrics
    cv_cost: float
    cv_threshold: float
    cv_auc_roc: float
    cv_accuracy: float
    cv_precision: float
    cv_recall: float
    cv_f1_score: float
    
    # Validation metrics
    val_cost: float
    val_auc_roc: float
    val_accuracy: float
    val_precision: float
    val_recall: float
    val_f1_score: float
    val_tp: int
    val_tn: int
    val_fp: int
    val_fn: int
    
    def log_to_mlflow(self, prefix=""):
        """Log all metrics to MLflow at once."""
        metrics_dict = asdict(self)
        for key, value in metrics_dict.items():
            mlflow.log_metric(f"{prefix}{key}", value)


############################################################
#                  Mlflow Context Manager                  #
############################################################

class MLflowExperiment:
    """Context manager for MLflow experiments with automatic logging."""
    
    def __init__(self, experiment_name: str, run_name: str, 
                 config: ModelConfig, 
                 preprocessing_config: PreprocessingConfig = None,
                 feature_validation_config: FeatureValidationConfig = None):
        self.experiment_name = experiment_name
        self.run_name = f"{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.config = config
        self.preprocessing_config = preprocessing_config
        self.feature_validation_config = feature_validation_config
        self.run = None
        
    def __enter__(self):
        mlflow.set_experiment(self.experiment_name)
        self.run = mlflow.start_run(run_name=self.run_name)
        
        # Log all configs at once
        mlflow.log_params(self.config.to_dict())
        if self.preprocessing_config:
            mlflow.log_params({f"prep_{k}": v for k, v in self.preprocessing_config.to_dict().items()})
        if self.feature_validation_config:
            mlflow.log_params({f"fv_{k}": v for k, v in self.feature_validation_config.to_dict().items()})
        
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.run:
            mlflow.end_run()
    
    def log_artifact_with_metadata(self, artifact_path: str, artifact_type: str):
        """Log artifact with metadata tags."""
        mlflow.log_artifact(artifact_path)
        mlflow.set_tag(f"{artifact_type}_logged", True)
        mlflow.set_tag(f"{artifact_type}_path", artifact_path)
    
    def log_model_with_signature(self, model, model_name: str, X_sample):
        """Log model with input/output signature, handling integer columns properly."""
        from mlflow.models.signature import infer_signature
        
        # Convert integer columns to float64 to avoid missing value issues
        if hasattr(X_sample, 'select_dtypes'):
            X_sample_converted = X_sample.copy()
            int_cols = X_sample_converted.select_dtypes(include=['int', 'int32', 'int64']).columns
            for col in int_cols:
                X_sample_converted[col] = X_sample_converted[col].astype('float64')
        else:
            X_sample_converted = X_sample.astype('float64') if X_sample.dtype in [np.int32, np.int64] else X_sample
        
        signature = infer_signature(X_sample_converted, model.predict_proba(X_sample))
        
        mlflow.sklearn.log_model(
            model, 
            name=f"{model_name}_model",
            signature=signature,
            input_example=X_sample_converted[:5]
        )
    
    def log_feature_importances(self, model, model_name: str, feature_names):
        """Extract and log feature importances for the model."""
        import matplotlib.pyplot as plt
        
        # Extract feature importances based on model type
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            # For linear models like LogisticRegression
            importances = np.abs(model.coef_[0])
        else:
            print(f"Model {model_name} does not have feature importances")
            return None
        
        # Create DataFrame with feature importances
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Save to CSV
        csv_path = f"feature_importances_{model_name}.csv"
        feature_importance_df.to_csv(csv_path, index=False)
        mlflow.log_artifact(csv_path)
        
        # Create and save visualization (top 20 features)
        plt.figure(figsize=(10, 8))
        top_features = feature_importance_df.head(20)
        plt.barh(range(len(top_features)), top_features['importance'])
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Importance')
        plt.title(f'Top 20 Feature Importances - {model_name.upper()}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        plot_path = f"feature_importances_{model_name}.png"
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        mlflow.log_artifact(plot_path)
        
        # Log top 10 as metrics for quick access
        for idx, row in feature_importance_df.head(10).iterrows():
            mlflow.log_metric(f"feat_imp_{row['feature'][:50]}", row['importance'])
        
        mlflow.set_tag("feature_importances_logged", True)
        
        return feature_importance_df
    

############################################################
#                       Modeling                           #
############################################################

def create_estimator(params, model_name, random_state):
    """Create ML model based on model name and parameters."""
    if model_name == "logreg":
        return LogisticRegression(
            C=params["C"],
            penalty="l2",
            solver="lbfgs",
            max_iter=params["max_iter"],
            random_state=random_state,
            n_jobs=-1,
        )
    
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            random_state=random_state,
            n_jobs=-1,
        )
    
    if model_name == "xgb":
        return XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            max_leaves=params["max_leaves"],
            min_child_weight=params["min_child_weight"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )
    
    if model_name == "lgbm":
        return LGBMClassifier(
            n_estimators=params["n_estimators"],
            num_leaves=params["num_leaves"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            max_depth=params["max_depth"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            min_split_gain=params["min_split_gain"],
            min_child_weight=params["min_child_weight"], 
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )
    
    raise ValueError(f"Unknown model: {model_name}")


def suggest_params(trial, model_name):
    """Suggest hyperparameters for a given model using Optuna trial."""
    params = {}
    
    if model_name == "logreg":
        params["C"] = trial.suggest_float("C", 1e-3, 1e2, log=True)
        params["max_iter"] = trial.suggest_int("max_iter", 200, 800)
    
    elif model_name == "rf":
        params["n_estimators"] = trial.suggest_int("n_estimators", 100, 500)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 30)
    
    elif model_name == "xgb":
        params["n_estimators"] = trial.suggest_int("n_estimators", 100, 500)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)
        params["max_leaves"] = trial.suggest_int("max_leaves", 20, 200)
        params["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 20)
        params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
        params["reg_alpha"] = trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
    
    elif model_name == "lgbm":
        params["n_estimators"] = trial.suggest_int("n_estimators", 100, 500)
        params["num_leaves"] = trial.suggest_int("num_leaves", 20, 200)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.2, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)
        params["reg_alpha"] = trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
        params["min_split_gain"] = trial.suggest_float("min_split_gain", 1e-3, 10.0, log=True)
        params["max_depth"] = trial.suggest_int("max_depth", 3, 15)
        params["min_child_weight"] = trial.suggest_int("min_child_weight", 1, 20)
    return params


def objective(trial, model_name, X_train, y_train, fn_cost, fp_cost, n_splits, random_state):
    """Objective function for Optuna hyperparameter optimization with SMOTE and cost-sensitive evaluation."""
    # SMOTE parameters
    smote_sampling = trial.suggest_float("smote_sampling", 0.5, 1.0)
    smote_k = trial.suggest_int("smote_k", 3, 10)

    # Model parameters
    model_params = suggest_params(trial, model_name)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_costs = []
    fold_thresholds = []
    fold_aucs = []
    fold_precisions = []
    fold_recalls = []
    fold_f1s = []
    fold_accuracies = []

    # Use positional indexing so DataFrame column names are preserved
    for train_idx, valid_idx in cv.split(X_train, y_train):
        if hasattr(X_train, "iloc"):
            X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[valid_idx]
        else:
            X_tr, X_val = X_train[train_idx], X_train[valid_idx]

        if hasattr(y_train, "iloc"):
            y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[valid_idx]
        else:
            y_tr, y_val = y_train[train_idx], y_train[valid_idx]

        # Apply SMOTE to training fold
        smote = SMOTE(
            sampling_strategy=smote_sampling,
            k_neighbors=smote_k,
            random_state=random_state
        )
        X_tr_resampled, y_tr_resampled = smote.fit_resample(X_tr, y_tr)

        # Train model
        estimator = create_estimator(model_params, model_name, random_state)
        estimator.fit(X_tr_resampled, y_tr_resampled)

        # Predict probabilities
        y_proba = estimator.predict_proba(X_val)[:, 1]

        # Find optimal threshold
        optimal_threshold, fold_cost = find_optimal_threshold(
            y_val, y_proba, fn_cost, fp_cost
        )

        fold_costs.append(fold_cost)
        fold_thresholds.append(optimal_threshold)
        fold_aucs.append(roc_auc_score(y_val, y_proba))
        fold_accuracies.append(accuracy_score(y_val, (y_proba >= optimal_threshold).astype(int)))
        fold_precisions.append(precision_score(y_val, (y_proba >= optimal_threshold).astype(int)))
        fold_recalls.append(recall_score(y_val, (y_proba >= optimal_threshold).astype(int)))
        fold_f1s.append(f1_score(y_val, (y_proba >= optimal_threshold).astype(int)))

    mean_cost = np.mean(fold_costs)
    mean_threshold = np.mean(fold_thresholds)

    trial.set_user_attr("mean_threshold", mean_threshold)
    trial.set_user_attr("std_threshold", np.std(fold_thresholds))
    trial.set_user_attr("auc_roc", np.mean(fold_aucs))
    trial.set_user_attr("accuracy", np.mean(fold_accuracies))
    trial.set_user_attr("precision", np.mean(fold_precisions))
    trial.set_user_attr("recall", np.mean(fold_recalls))
    trial.set_user_attr("f1_score", np.mean(fold_f1s))

    return mean_cost


def optimize_model(
    model_name: str,
    X_train, y_train,
    X_val, y_val,
    config: ModelConfig,
    mlflow_exp: MLflowExperiment
):
    """
    Optimize a single model with clean MLflow logging.
    """
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=10,  # Don't prune first 10 trials
        n_warmup_steps=2,     # Wait 2 CV folds before pruning
        interval_steps=1
    ) if config.use_pruning else optuna.pruners.NopPruner()
    
    # Optimize with Optuna
    study = optuna.create_study(
        direction="minimize",
        pruner=pruner,
        study_name=f"{model_name}_optimization"
    )
    
    obj = partial(
        objective,
        model_name=model_name,
        X_train=X_train,
        y_train=y_train,
        fn_cost=config.fn_cost,
        fp_cost=config.fp_cost,
        n_splits=config.n_cv_splits,
        random_state=config.random_state
    )
    study.optimize(obj, n_trials=config.n_trials, show_progress_bar=True)
    
    # Extract best results
    best_params = study.best_trial.params
    best_threshold = study.best_trial.user_attrs["mean_threshold"]
    
    # Log best params as a dict (cleaner than individual params)
    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    
    # Retrain best model
    smote = SMOTE(
        sampling_strategy=best_params["smote_sampling"],
        k_neighbors=best_params["smote_k"],
        random_state=config.random_state
    )
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    # Save smote artifact
    smote_path = f"smote_{model_name}.pkl"
    joblib.dump(smote, smote_path)
    mlflow_exp.log_artifact_with_metadata(smote_path, artifact_type="smote")
    
    model_params = {k: v for k, v in best_params.items() 
                   if k not in ["smote_sampling", "smote_k"]}
    final_model = create_estimator(model_params, model_name, config.random_state)
    final_model.fit(X_train_resampled, y_train_resampled)
    
    # Compute all metrics at once
    y_val_proba = final_model.predict_proba(X_val)[:, 1]
    y_val_pred = (y_val_proba >= best_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, y_val_pred).ravel()
    
    metrics = ModelMetrics(
        # CV metrics from study
        cv_cost=study.best_value,
        cv_threshold=best_threshold,
        cv_auc_roc=study.best_trial.user_attrs.get("auc_roc", 0),
        cv_accuracy=study.best_trial.user_attrs.get("accuracy", 0),
        cv_precision=study.best_trial.user_attrs.get("precision", 0),
        cv_recall=study.best_trial.user_attrs.get("recall", 0),
        cv_f1_score=study.best_trial.user_attrs.get("f1_score", 0),
        # Validation metrics
        val_cost=compute_cost(y_val, y_val_pred, config.fn_cost, config.fp_cost),
        val_auc_roc=roc_auc_score(y_val, y_val_proba),
        val_accuracy=accuracy_score(y_val, y_val_pred),
        val_precision=precision_score(y_val, y_val_pred, zero_division=0),
        val_recall=recall_score(y_val, y_val_pred),
        val_f1_score=f1_score(y_val, y_val_pred),
        val_tp=int(tp), val_tn=int(tn), val_fp=int(fp), val_fn=int(fn)
    )
    
    # Log all metrics at once
    metrics.log_to_mlflow()
    
    # Log model with signature
    mlflow_exp.log_model_with_signature(final_model, model_name, X_train_resampled[:5])
    
    # Log feature importances
    feature_names = X_train.columns.tolist() if hasattr(X_train, 'columns') else [f"feature_{i}" for i in range(X_train.shape[1])]
    feature_importance_df = mlflow_exp.log_feature_importances(final_model, model_name, feature_names)
    
    return {
        "model": final_model,
        "metrics": metrics,
        "best_params": best_params,
        "study": study,
        "feature_importances": feature_importance_df
    }


def train_models(
    model_names=None,
    preprocessing_config: PreprocessingConfig = None,
    model_config: ModelConfig = None,
    feature_validation_config: FeatureValidationConfig = None
):
    """
    Main training pipeline with clean MLflow logging.
    """
    if model_names is None:
        model_names = ["logreg", "rf", "xgb", "lgbm"]

    if preprocessing_config is None:
        preprocessing_config = PreprocessingConfig()

    if feature_validation_config is None:
        feature_validation_config = FeatureValidationConfig()
    
    # Preprocessing data
    print(f"\n{'='*60}")
    print(f"Preprocessing Data")
    print(f"{'='*60}")
    data = preprocess_full_pipeline(preprocessing_config, feature_validation_config)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        data["train_data"],
        data["train_labels"],
        test_size=model_config.validation_split if model_config else 0.2,
        random_state=42,
        stratify=data["train_labels"]
    )

    # Optional feature selection
    selected_features = None
    if model_config and model_config.use_feature_selection:
        from feature_selection import quick_feature_selection_pipeline

        print(f"\n{'='*60}")
        print(f"Feature Selection Enabled")
        print(f"{'='*60}")
        print(f"Method: {model_config.feature_selection_method}")
        print(f"Target features: {model_config.n_features_to_select}")

        X_train, X_val, selected_features = quick_feature_selection_pipeline(
            X_train, y_train, X_val,
            target_features=model_config.n_features_to_select,
            method=model_config.feature_selection_method
        )

        print(f"✓ Feature selection complete")
        print(f"New feature count: {X_train.shape[1]}")

    results = {}
    
    # Train each model
    for model_name in model_names:
        print(f"\n{'='*60}")
        print(f"Training {model_name.upper()}")
        print(f"{'='*60}")
        
        # Create model config if not provided
        if model_config is None:
            model_config = ModelConfig(model_name=model_name)
        else:
            model_config.model_name = model_name
        
        # Use context manager for clean MLflow logging
        with MLflowExperiment(
            experiment_name="home_credit_default_risk",
            run_name=model_name,
            config=model_config,
            preprocessing_config=preprocessing_config
        ) as mlflow_exp:
            
            # Log preprocessing artifacts
            mlflow.log_input(data["train_df_mlflow"], context="training")
            mlflow_exp.log_artifact_with_metadata(data["pipeline_path"], "preprocessing_pipeline")

            # Log feature validation artifacts
            if "feature_validator" in data:
                data["feature_validator"].log_artifacts_to_mlflow()

            # Log dataset metadata
            mlflow.log_params(data["metadata"])

            # Log feature selection info
            if selected_features is not None:
                mlflow.log_param("feature_selection_enabled", True)
                mlflow.log_param("n_selected_features", len(selected_features))
                # Save selected features to file
                selected_features_df = pd.DataFrame({'feature': selected_features})
                selected_features_path = f"selected_features_{model_name}.csv"
                selected_features_df.to_csv(selected_features_path, index=False)
                mlflow_exp.log_artifact_with_metadata(selected_features_path, "selected_features")
            else:
                mlflow.log_param("feature_selection_enabled", False)

            # Optimize model
            result = optimize_model(
                model_name=model_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                config=model_config,
                mlflow_exp=mlflow_exp
            )
            
            results[model_name] = result
            
            # Print summary
            print(f"\n{model_name.upper()} Results:")
            print(f"  CV Cost: {result['metrics'].cv_cost:.2f}")
            print(f"  Val Cost: {result['metrics'].val_cost:.2f}")
            print(f"  Val AUC-ROC: {result['metrics'].val_auc_roc:.4f}")
            
            # Print top 5 features
            if result['feature_importances'] is not None:
                print(f"\n  Top 5 Features:")
                for idx, row in result['feature_importances'].head(5).iterrows():
                    print(f"    {row['feature']}: {row['importance']:.4f}")
    
    return results, data

## Example usage:
# preprocessing_config = PreprocessingConfig(debug=False)
# model_config = ModelConfig(model_name="lgbm", n_trials=50)
# results, data = train_models(
#     model_names=["lgbm"],
#     preprocessing_config=preprocessing_config,
#     model_config=model_config
# )