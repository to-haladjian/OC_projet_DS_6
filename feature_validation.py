"""
Feature Quality Validation Module
Validates feature quality through visualizations and descriptive statistics
"""

from logging import config
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, ks_2samp
import warnings
warnings.filterwarnings('ignore')

from dataclasses import dataclass
from typing import List, Dict, Tuple
import json

@dataclass
class FeatureValidationConfig:
    """Configuration for feature validation."""
    n_top_features: int = 20  # Number of top features to analyze
    correlation_threshold: float = 0.8  # Threshold for high correlation
    variance_threshold: float = 0  # Minimum variance threshold
    missing_threshold: float = 0.5  # Maximum missing percentage allowed
    output_dir: str = "feature_validation_results"
    random_state: int = 42
    
    # NEW: Feature removal flags
    remove_high_correlation: bool = True  # Remove highly correlated features
    remove_low_variance: bool = True  # Remove low variance features
    remove_high_missing: bool = True  # Remove features with too many missing values
    
    def to_dict(self):
        """Convert config to dictionary for MLflow logging."""
        return {
            'n_top_features': self.n_top_features,
            'correlation_threshold': self.correlation_threshold,
            'variance_threshold': self.variance_threshold,
            'missing_threshold': self.missing_threshold,
            'remove_high_correlation': self.remove_high_correlation,
            'remove_low_variance': self.remove_low_variance,
            'remove_high_missing': self.remove_high_missing,
            'random_state': self.random_state
        }


class FeatureValidator:
    """Validates feature quality through comprehensive analysis."""
    
    def __init__(self, config: FeatureValidationConfig = None):
        if config is None:
            config = FeatureValidationConfig()
        self.config = config
        self._create_output_dir()
        self.validation_report = {}
    
    def _create_output_dir(self):
        """Create output directory for validation artifacts."""
        import os
        os.makedirs(self.config.output_dir, exist_ok=True)
    
    def validate_all(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """
        Run all validation checks and generate comprehensive report.
        Note: Feature importance validation must be done AFTER model training.
        
        Args:
            X: Feature matrix
            y: Target variable
            
        Returns:
            Dictionary with validation results
        """
        print("=" * 80)
        print("FEATURE QUALITY VALIDATION (PRE-TRAINING)")
        print("=" * 80)
        
        # 1. Basic statistics
        print("\n[1/6] Computing basic statistics...")
        self.validation_report['basic_stats'] = self._compute_basic_stats(X, y)
        
        # 2. Missing values analysis
        print("[2/6] Analyzing missing values...")
        self.validation_report['missing_analysis'] = self._analyze_missing_values(X)
        
        # 3. Variance analysis
        print("[3/6] Analyzing feature variance...")
        self.validation_report['variance_analysis'] = self._analyze_variance(X)
        
        # 4. Correlation analysis
        print("[4/6] Analyzing feature correlations...")
        self.validation_report['correlation_analysis'] = self._analyze_correlations(X, y)
        
        # 5. Target correlation analysis
        print("[5/6] Analyzing target correlations...")
        self.validation_report['target_correlation'] = self._analyze_target_correlation(X, y)
        
        # 6. Distribution analysis
        print("[6/6] Analyzing feature distributions...")
        self.validation_report['distribution_analysis'] = self._analyze_distributions(X, y)
        
        # Generate summary report
        self._generate_summary_report()
        
        # Save full report
        self._save_report()
        
        print("\n" + "=" * 80)
        print(f"Validation complete! Results saved to: {self.config.output_dir}")
        print("=" * 80)
        
        return self.validation_report
    
    def validate_feature_importances(self, X: pd.DataFrame, y: pd.Series, 
                                    feature_importances: pd.DataFrame,
                                    model_name: str = "model") -> Dict:
        """
        Validate feature importances AFTER model training.
        This is a separate method called post-training.
        
        Args:
            X: Feature matrix (preprocessed)
            y: Target variable
            feature_importances: DataFrame with columns ['feature', 'importance']
            model_name: Name of the model for file naming
            
        Returns:
            Dictionary with importance validation results
        """
        print("\n" + "=" * 80)
        print(f"FEATURE IMPORTANCE VALIDATION - {model_name.upper()}")
        print("=" * 80)
        
        validation_result = self._validate_importances(X, y, feature_importances, model_name)
        
        # Save to separate file
        import json
        with open(f"{self.config.output_dir}/importance_validation_{model_name}.json", 'w') as f:
            json.dump(validation_result, f, indent=2)
        
        print(f"✓ Importance validation saved to: {self.config.output_dir}/importance_validation_{model_name}.json")
        
        return validation_result
    
    def _compute_basic_stats(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compute basic descriptive statistics."""
        stats_dict = {
            'n_samples': len(X),
            'n_features': len(X.columns),
            'target_distribution': y.value_counts().to_dict(),
            'target_balance': (y.value_counts(normalize=True) * 100).to_dict()
        }
        
        # Descriptive statistics
        desc_stats = X.describe().T
        desc_stats['missing_pct'] = (X.isnull().sum() / len(X)) * 100
        desc_stats.to_csv(f"{self.config.output_dir}/descriptive_statistics.csv")
        
        print(f"  ✓ Dataset: {stats_dict['n_samples']:,} samples, {stats_dict['n_features']} features")
        print(f"  ✓ Target balance: {stats_dict['target_balance']}")
        
        return stats_dict
    
    def _analyze_missing_values(self, X: pd.DataFrame) -> Dict:
        """Analyze missing values pattern."""
        missing_pct = (X.isnull().sum() / len(X)) * 100
        missing_features = missing_pct[missing_pct > 0].sort_values(ascending=False)
        
        # Create visualization
        if len(missing_features) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(15, 5))
            
            # Plot 1: Top features with missing values
            top_missing = missing_features.head(20)
            axes[0].barh(range(len(top_missing)), top_missing.values)
            axes[0].set_yticks(range(len(top_missing)))
            axes[0].set_yticklabels(top_missing.index)
            axes[0].set_xlabel('Missing %')
            axes[0].set_title('Top 20 Features with Missing Values')
            axes[0].invert_yaxis()
            
            # Plot 2: Distribution of missing percentages
            axes[1].hist(missing_pct[missing_pct > 0], bins=30, edgecolor='black')
            axes[1].set_xlabel('Missing %')
            axes[1].set_ylabel('Number of Features')
            axes[1].set_title('Distribution of Missing Values')
            axes[1].axvline(self.config.missing_threshold * 100, 
                           color='red', linestyle='--', 
                           label=f'Threshold ({self.config.missing_threshold*100}%)')
            axes[1].legend()
            
            plt.tight_layout()
            plt.savefig(f"{self.config.output_dir}/missing_values_analysis.png", 
                       dpi=150, bbox_inches='tight')
            plt.close()
        
        # Identify problematic features
        problematic = missing_features[missing_features > self.config.missing_threshold * 100]
        
        print(f"  ✓ Features with missing values: {len(missing_features)}")
        print(f"  ⚠ Features with >{self.config.missing_threshold*100}% missing: {len(problematic)}")
        
        return {
            'n_features_with_missing': len(missing_features),
            'n_problematic_features': len(problematic),
            'problematic_features': problematic.to_dict(),
            'top_missing': missing_features.head(10).to_dict()
        }
    
    def _analyze_variance(self, X: pd.DataFrame) -> Dict:
        """Analyze feature variance."""
        variances = X.var()
        low_variance = variances[variances <= self.config.variance_threshold]
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Variance distribution
        axes[0].hist(np.log10(variances[variances > 0] + 1e-10), bins=50, edgecolor='black')
        axes[0].set_xlabel('Log10(Variance)')
        axes[0].set_ylabel('Number of Features')
        axes[0].set_title('Distribution of Feature Variances')
        axes[0].axvline(np.log10(self.config.variance_threshold), 
                       color='red', linestyle='--', label='Threshold')
        axes[0].legend()
        
        # Plot 2: Top low variance features
        if len(low_variance) > 0:
            top_low = low_variance.sort_values().head(20)
            axes[1].barh(range(len(top_low)), top_low.values)
            axes[1].set_yticks(range(len(top_low)))
            axes[1].set_yticklabels(top_low.index)
            axes[1].set_xlabel('Variance')
            axes[1].set_title('Top 20 Low Variance Features')
            axes[1].invert_yaxis()
        else:
            axes[1].text(0.5, 0.5, 'No low variance features found', 
                        ha='center', va='center', transform=axes[1].transAxes)
        
        plt.tight_layout()
        plt.savefig(f"{self.config.output_dir}/variance_analysis.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Low variance features (<= {self.config.variance_threshold}): {len(low_variance)}")
        
        return {
            'n_low_variance': len(low_variance),
            'low_variance_features': low_variance.to_dict(),
            'variance_stats': {
                'mean': float(variances.mean()),
                'median': float(variances.median()),
                'min': float(variances.min()),
                'max': float(variances.max())
            }
        }
    
    def _analyze_correlations(self, X: pd.DataFrame, y: pd.Series = None) -> Dict:
        """Analyze feature correlations and identify features to remove."""
        # Compute full correlation matrix
        corr_matrix = X.corr()
        
        # Find highly correlated pairs
        high_corr_pairs = []
        features_to_remove = set()
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > self.config.correlation_threshold:
                    feat1 = corr_matrix.columns[i]
                    feat2 = corr_matrix.columns[j]
                    corr_val = corr_matrix.iloc[i, j]
                    
                    high_corr_pairs.append({
                        'feature1': feat1,
                        'feature2': feat2,
                        'correlation': corr_val
                    })
                    
                    # Decide which feature to remove
                    if y is not None:
                        # Keep feature with higher correlation to target
                        corr1 = abs(stats.pearsonr(X[feat1].fillna(X[feat1].mean()), y)[0])
                        corr2 = abs(stats.pearsonr(X[feat2].fillna(X[feat2].mean()), y)[0])
                        feature_to_remove = feat1 if corr1 < corr2 else feat2
                    else:
                        # Keep feature with lower average correlation to all other features
                        avg_corr1 = corr_matrix[feat1].abs().mean()
                        avg_corr2 = corr_matrix[feat2].abs().mean()
                        feature_to_remove = feat1 if avg_corr1 > avg_corr2 else feat2
                    
                    features_to_remove.add(feature_to_remove)
        
        # Save list of features to remove
        if features_to_remove:
            removal_df = pd.DataFrame({
                'feature': list(features_to_remove),
                'reason': 'High correlation with other feature'
            })
            removal_df.to_csv(f"{self.config.output_dir}/features_to_remove_correlation.csv", index=False)
        
        # Visualization: Correlation heatmap (before removal)
        plt.figure(figsize=(12, 10))
        
        # Show only top correlated features for readability
        if len(corr_matrix) > 50:
            # Select top 50 features by average absolute correlation
            avg_corr = corr_matrix.abs().mean().sort_values(ascending=False)
            top_features = avg_corr.head(50).index
            corr_subset = corr_matrix.loc[top_features, top_features]
        else:
            corr_subset = corr_matrix
        
        sns.heatmap(corr_subset, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
                   xticklabels=True, yticklabels=True)
        plt.title('Feature Correlation Heatmap (Before Removal)')
        plt.tight_layout()
        plt.savefig(f"{self.config.output_dir}/correlation_heatmap.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Highly correlated pairs (>{self.config.correlation_threshold}): {len(high_corr_pairs)}")
        print(f"  ⚠ Features to remove due to high correlation: {len(features_to_remove)}")
        
        return {
            'n_high_corr_pairs': len(high_corr_pairs),
            'high_corr_pairs': high_corr_pairs[:20],  # Top 20
            'features_to_remove': list(features_to_remove),
            'n_features_to_remove': len(features_to_remove),
            'correlation_stats': {
                'mean_abs_corr': float(corr_matrix.abs().mean().mean()),
                'max_corr': float(corr_matrix.abs().max().max())
            }
        }
    
    def _analyze_target_correlation(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Analyze correlation with target variable."""
        correlations = {}
        
        for col in X.columns:
            if X[col].dtype in ['int64', 'float64']:
                # Pearson correlation for continuous features
                corr, pval = stats.pearsonr(X[col].fillna(X[col].mean()), y)
                correlations[col] = {'correlation': corr, 'p_value': pval}
        
        # Convert to DataFrame and sort
        corr_df = pd.DataFrame(correlations).T
        corr_df = corr_df.reindex(corr_df['correlation'].abs().sort_values(ascending=False).index)
        
        # Save to CSV
        corr_df.to_csv(f"{self.config.output_dir}/target_correlations.csv")
        
        # Visualization: Top correlations with target
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Top positive correlations
        top_pos = corr_df.nlargest(20, 'correlation')
        axes[0].barh(range(len(top_pos)), top_pos['correlation'].values, color='green', alpha=0.6)
        axes[0].set_yticks(range(len(top_pos)))
        axes[0].set_yticklabels(top_pos.index)
        axes[0].set_xlabel('Correlation with Target')
        axes[0].set_title('Top 20 Positive Correlations')
        axes[0].invert_yaxis()
        
        # Top negative correlations
        top_neg = corr_df.nsmallest(20, 'correlation')
        axes[1].barh(range(len(top_neg)), top_neg['correlation'].values, color='red', alpha=0.6)
        axes[1].set_yticks(range(len(top_neg)))
        axes[1].set_yticklabels(top_neg.index)
        axes[1].set_xlabel('Correlation with Target')
        axes[1].set_title('Top 20 Negative Correlations')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f"{self.config.output_dir}/target_correlation_analysis.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        # Statistical significance
        significant = corr_df[corr_df['p_value'] < 0.05]
        
        print(f"  ✓ Statistically significant features (p<0.05): {len(significant)}")
        print(f"  ✓ Max correlation: {corr_df['correlation'].abs().max():.4f}")
        
        return {
            'n_significant': len(significant),
            'top_positive': corr_df.nlargest(10, 'correlation')['correlation'].to_dict(),
            'top_negative': corr_df.nsmallest(10, 'correlation')['correlation'].to_dict(),
            'max_correlation': float(corr_df['correlation'].abs().max())
        }
    
    def _analyze_distributions(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Analyze feature distributions and separability."""
        # Sample features for distribution analysis
        n_features_to_plot = min(12, len(X.columns))
        
        # Select features with highest variance
        top_features = X.var().nlargest(n_features_to_plot).index
        
        # Create distribution plots
        fig, axes = plt.subplots(3, 4, figsize=(20, 12))
        axes = axes.flatten()
        
        distribution_quality = {}
        
        for idx, feature in enumerate(top_features):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            
            # Plot distributions for each class
            for class_val in y.unique():
                data = X.loc[y == class_val, feature].dropna()
                ax.hist(data, alpha=0.5, label=f'Class {class_val}', bins=30)
            
            ax.set_xlabel(feature)
            ax.set_ylabel('Frequency')
            ax.set_title(f'{feature[:40]}...' if len(feature) > 40 else feature)
            ax.legend()
            
            # Compute KS statistic for separability
            class_0_data = X.loc[y == 0, feature].dropna()
            class_1_data = X.loc[y == 1, feature].dropna()
            
            if len(class_0_data) > 0 and len(class_1_data) > 0:
                ks_stat, ks_pval = ks_2samp(class_0_data, class_1_data)
                distribution_quality[feature] = {
                    'ks_statistic': ks_stat,
                    'ks_pvalue': ks_pval,
                    'separable': ks_pval < 0.05
                }
        
        plt.tight_layout()
        plt.savefig(f"{self.config.output_dir}/feature_distributions.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        separable_features = sum(1 for v in distribution_quality.values() if v['separable'])
        
        print(f"  ✓ Analyzed {len(distribution_quality)} features")
        print(f"  ✓ Features with significant separation: {separable_features}")
        
        return {
            'n_analyzed': len(distribution_quality),
            'n_separable': separable_features,
            'distribution_quality': distribution_quality
        }
    
    def _validate_importances(self, X: pd.DataFrame, y: pd.Series, 
                            feature_importances: pd.DataFrame) -> Dict:
        """Validate feature importances match actual predictive power."""
        # Get top features by importance
        top_features = feature_importances.nlargest(
            self.config.n_top_features, 'importance'
        )['feature'].values
        
        # Compute actual correlation for top features
        actual_correlations = {}
        for feature in top_features:
            if feature in X.columns:
                corr, pval = stats.pearsonr(X[feature].fillna(X[feature].mean()), y)
                actual_correlations[feature] = {'correlation': abs(corr), 'p_value': pval}
        
        # Create comparison plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        importances = []
        correlations = []
        labels = []
        
        for feature in top_features:
            if feature in actual_correlations:
                imp = feature_importances[
                    feature_importances['feature'] == feature
                ]['importance'].values[0]
                importances.append(imp)
                correlations.append(actual_correlations[feature]['correlation'])
                labels.append(feature[:30])
        
        x = np.arange(len(labels))
        width = 0.35
        
        ax.barh(x - width/2, importances, width, label='Model Importance', alpha=0.8)
        ax.barh(x + width/2, correlations, width, label='Actual Correlation', alpha=0.8)
        
        ax.set_yticks(x)
        ax.set_yticklabels(labels)
        ax.set_xlabel('Value')
        ax.set_title('Feature Importance vs Actual Correlation')
        ax.legend()
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(f"{self.config.output_dir}/importance_validation.png", 
                   dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Validated top {len(top_features)} features")
        
        return {
            'top_features': list(top_features),
            'correlation_validation': actual_correlations
        }
    
    def _generate_summary_report(self):
        """Generate summary report."""
        summary = []
        summary.append("=" * 80)
        summary.append("FEATURE VALIDATION SUMMARY")
        summary.append("=" * 80)
        summary.append("")
        
        # Basic info
        summary.append(f"Dataset Size: {self.validation_report['basic_stats']['n_samples']:,} samples")
        summary.append(f"Number of Features: {self.validation_report['basic_stats']['n_features']}")
        summary.append(f"Target Balance: {self.validation_report['basic_stats']['target_balance']}")
        summary.append("")
        
        # Quality issues
        summary.append("QUALITY ISSUES FOUND:")
        summary.append("-" * 80)
        
        missing = self.validation_report['missing_analysis']
        summary.append(f"[OK] Missing Values: {missing['n_features_with_missing']} features")
        summary.append(f"  [WARNING] Problematic (>{self.config.missing_threshold*100}%): {missing['n_problematic_features']}")
        
        variance = self.validation_report['variance_analysis']
        summary.append(f"[OK] Low Variance: {variance['n_low_variance']} features")
        
        corr = self.validation_report['correlation_analysis']
        summary.append(f"[OK] High Correlations: {corr['n_high_corr_pairs']} pairs")
        summary.append("")
        
        # Predictive power
        summary.append("PREDICTIVE POWER:")
        summary.append("-" * 80)
        
        target_corr = self.validation_report['target_correlation']
        summary.append(f"[OK] Significant features (p<0.05): {target_corr['n_significant']}")
        summary.append(f"[OK] Max correlation with target: {target_corr['max_correlation']:.4f}")
        
        if 'distribution_analysis' in self.validation_report:
            dist = self.validation_report['distribution_analysis']
            summary.append(f"[OK] Features with significant separation: {dist['n_separable']}/{dist['n_analyzed']}")
        
        summary.append("")
        summary.append("=" * 80)
        
        summary_text = "\n".join(summary)
        print("\n" + summary_text)
        
        # Save to file with UTF-8 encoding
        with open(f"{self.config.output_dir}/validation_summary.txt", 'w', encoding='utf-8') as f:
            f.write(summary_text)
    
    def get_cleaned_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Return cleaned dataset with problematic features removed based on config flags.
        
        Returns:
            DataFrame with features removed based on validation results and config
        """
        if not self.validation_report:
            raise ValueError("Must run validate_all() before getting cleaned features")
        
        features_to_remove = set()
        removal_reasons = {}
        
        # 1. Remove features with too many missing values (if enabled)
        if self.config.remove_high_missing and 'missing_analysis' in self.validation_report:
            problematic_missing = self.validation_report['missing_analysis']['problematic_features']
            for feat in problematic_missing.keys():
                features_to_remove.add(feat)
                removal_reasons[feat] = f"High missing values: {problematic_missing[feat]:.1f}%"
        
        # 2. Remove low variance features (if enabled)
        if self.config.remove_low_variance and 'variance_analysis' in self.validation_report:
            low_var_features = self.validation_report['variance_analysis']['low_variance_features']
            for feat in low_var_features.keys():
                features_to_remove.add(feat)
                removal_reasons[feat] = f"Low variance: {low_var_features[feat]:.6f}"
        
        # 3. Remove highly correlated features (if enabled)
        if self.config.remove_high_correlation and 'correlation_analysis' in self.validation_report:
            corr_features = self.validation_report['correlation_analysis']['features_to_remove']
            for feat in corr_features:
                features_to_remove.add(feat)
                if feat not in removal_reasons:
                    removal_reasons[feat] = "High correlation with another feature"
        
        # Create removal report
        if features_to_remove:
            removal_df = pd.DataFrame([
                {'feature': feat, 'reason': removal_reasons[feat]}
                for feat in features_to_remove
            ])
            removal_df.to_csv(f"{self.config.output_dir}/all_features_removed.csv", index=False)
            
            print(f"\n{'='*80}")
            print(f"FEATURE REMOVAL SUMMARY")
            print(f"{'='*80}")
            print(f"Total features to remove: {len(features_to_remove)}")
            print(f"Features remaining: {len(X.columns) - len(features_to_remove)}")
            print(f"\nRemoval breakdown:")
            
            if self.config.remove_high_correlation:
                n_corr = len([f for f in features_to_remove if 'correlation' in removal_reasons.get(f, '')])
                print(f"  - High correlation: {n_corr}")
            else:
                print(f"  - High correlation: DISABLED")
            
            if self.config.remove_high_missing:
                n_missing = len([f for f in features_to_remove if 'missing' in removal_reasons.get(f, '').lower()])
                print(f"  - Too many missing: {n_missing}")
            else:
                print(f"  - Too many missing: DISABLED")
            
            if self.config.remove_low_variance:
                n_var = len([f for f in features_to_remove if 'variance' in removal_reasons.get(f, '')])
                print(f"  - Low variance: {n_var}")
            else:
                print(f"  - Low variance: DISABLED")
                
            print(f"{'='*80}\n")
        else:
            print("\nNo features to remove based on current criteria and thresholds.")
        
        # Remove features
        X_cleaned = X.drop(columns=[f for f in features_to_remove if f in X.columns])
        
        # Store removal info for later access
        self.features_removed = {
            'features': list(features_to_remove),
            'reasons': removal_reasons,
            'n_removed': len(features_to_remove)
        }
        
        return X_cleaned
    
    def _save_report(self):
        """Save full validation report to JSON."""

        def convert_to_serializable(obj):
            """Recursively convert numpy types to Python native types."""
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, (np.bool_, bool)):
                return bool(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        # Convert to JSON-serializable format
        report_copy = convert_to_serializable(self.validation_report)

        with open(f"{self.config.output_dir}/validation_report.json", 'w', encoding='utf-8') as f:
            json.dump(report_copy, f, indent=2, ensure_ascii=False)

    def log_artifacts_to_mlflow(self):
        """
        Log all feature validation artifacts to MLflow.
        This should be called within an active MLflow run.
        """
        try:
            import mlflow
        except ImportError:
            print("MLflow not installed. Skipping artifact logging.")
            return

        import os

        # List of all possible artifacts generated by feature validation
        artifacts = [
            'descriptive_statistics.csv',
            'missing_values_analysis.png',
            'variance_analysis.png',
            'features_to_remove_correlation.csv',
            'correlation_heatmap.png',
            'target_correlations.csv',
            'target_correlation_analysis.png',
            'feature_distributions.png',
            'validation_summary.txt',
            'validation_report.json',
            'all_features_removed.csv'
        ]

        logged_count = 0
        for artifact_name in artifacts:
            artifact_path = os.path.join(self.config.output_dir, artifact_name)
            if os.path.exists(artifact_path):
                try:
                    mlflow.log_artifact(artifact_path, artifact_path="feature_validation")
                    logged_count += 1
                except Exception as e:
                    print(f"Warning: Failed to log {artifact_name}: {e}")

        # Log the validation config as well
        try:
            config_dict = self.config.to_dict()
            for key, value in config_dict.items():
                mlflow.log_param(f"fv_{key}", value)
        except Exception as e:
            print(f"Warning: Failed to log validation config: {e}")

        print(f"✓ Logged {logged_count} feature validation artifacts to MLflow")
        mlflow.set_tag("feature_validation_artifacts_logged", True)


def validate_features(X: pd.DataFrame, y: pd.Series, 
                     config: FeatureValidationConfig = None) -> Dict:
    """
    Main function to validate feature quality BEFORE model training.
    
    Args:
        X: Feature matrix (raw, before preprocessing)
        y: Target variable
        config: Optional validation configuration
        
    Returns:
        Dictionary with validation results
    """
    if config is None:
        config = FeatureValidationConfig()
    validator = FeatureValidator(config)
    return validator.validate_all(X, y)


def validate_model_importances(X: pd.DataFrame, y: pd.Series,
                               feature_importances: pd.DataFrame,
                               model_name: str = "model",
                               config: FeatureValidationConfig = None) -> Dict:
    """
    Validate feature importances AFTER model training.
    
    Args:
        X: Feature matrix (preprocessed)
        y: Target variable  
        feature_importances: DataFrame with columns ['feature', 'importance']
        model_name: Name of the model
        config: Optional validation configuration
        
    Returns:
        Dictionary with importance validation results
    """
    validator = FeatureValidator(config)
    return validator.validate_feature_importances(X, y, feature_importances, model_name)


# Example usage
if __name__ == "__main__":
    # Example with synthetic data
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=10000,
        n_features=50,
        n_informative=30,
        n_redundant=10,
        random_state=42
    )
    
    X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    y_series = pd.Series(y)
    
    # Run validation
    results = validate_features(X_df, y_series)