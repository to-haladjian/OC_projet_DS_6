# Feature Reduction Guide (Without PCA)

## Overview

This guide explains how to reduce the number of features in your model training to speed up training time **without using dimensionality reduction techniques like PCA**.

## Why Feature Selection Instead of PCA?

- **Interpretability**: Keep original features, making models easier to interpret
- **No information loss**: Select the best features rather than transforming them
- **Domain knowledge**: Feature names remain meaningful
- **Simpler pipeline**: No need to inverse transform or manage PCA components

## Available Approaches

### 1. Aggressive Preprocessing Thresholds

**When to use**: Quick wins without additional complexity

**How it works**: Remove features during preprocessing based on:
- High correlation with other features (threshold: 0.80-0.85 instead of 0.90)
- Low variance (threshold: 0.03-0.05 instead of 0.01)
- High missing values (threshold: 0.30-0.40 instead of 0.50)

**Implementation**:
```python
preprocessing_config = PreprocessingConfig(
    validation_correlation_threshold=0.80,  # Lower = more aggressive
    validation_variance_threshold=0.05,      # Higher = more aggressive
    validation_missing_threshold=0.30        # Lower = more aggressive
)
```

**Expected speedup**: 1.5-2x

---

### 2. Feature Selection by Importance

**When to use**: Maximum control over feature count

**How it works**:
1. Train a quick LightGBM model
2. Get feature importances
3. Keep only top N features

**Implementation**:
```python
model_config = ModelConfig(
    model_name="lgbm",
    use_feature_selection=True,
    n_features_to_select=200,  # Adjust based on needs
    feature_selection_method="lightgbm"
)
```

**Expected speedup**: 3-5x (depending on feature count)

---

### 3. Combined Approach (RECOMMENDED)

**When to use**: Best balance of speed and performance

**How it works**:
1. Remove bad features with aggressive preprocessing
2. Select top features by importance

**Implementation**:
```python
preprocessing_config = PreprocessingConfig(
    validation_correlation_threshold=0.82,
    validation_variance_threshold=0.03,
    validation_missing_threshold=0.35
)

model_config = ModelConfig(
    model_name="lgbm",
    use_feature_selection=True,
    n_features_to_select=150
)
```

**Expected speedup**: 4-8x

---

## Quick Start

### Step 1: Test Different Feature Counts

Run the analysis script to find optimal feature count:

```bash
python test_feature_selection.py
```

This will:
- Test different feature counts (50, 100, 150, 200, 300, all)
- Measure training time for each
- Measure model performance for each
- Generate visualization showing trade-offs
- Recommend optimal configuration

### Step 2: Use Recommended Configuration

Based on the analysis, update your training:

```python
from example_fast_training import example_3_combined

# Run training with recommended settings
results, data = example_3_combined()
```

---

## Feature Count Recommendations

Based on typical results:

| Feature Count | Training Speed | Performance Retention | Use Case |
|---------------|----------------|----------------------|----------|
| 500+ | Baseline (1x) | 100% | Production, final model |
| 200-300 | 3-4x faster | 99-100% | Good balance, recommended |
| 150-200 | 4-5x faster | 97-99% | Fast iteration |
| 100-150 | 5-7x faster | 95-97% | Quick experiments |
| 50-100 | 8-10x faster | 90-95% | Rapid prototyping |

---

## Files Created

### Core Modules

1. **`feature_selection.py`**: Feature selection utilities
   - `select_features_by_importance()`: LightGBM or mutual information
   - `select_features_by_correlation()`: Correlation with target
   - `quick_feature_selection_pipeline()`: All-in-one function

2. **Updated `modeling.py`**: Integrated feature selection
   - New `ModelConfig` parameters for feature selection
   - Automatic feature selection when enabled
   - MLflow logging of selected features

### Analysis & Examples

3. **`test_feature_selection.py`**: Performance analysis
   - Tests multiple feature counts
   - Generates visualizations
   - Provides recommendations
   - Saves results to CSV

4. **`example_fast_training.py`**: Example configurations
   - 5 different approaches with different speed/accuracy trade-offs
   - Ready-to-run examples
   - Well-documented

---

## Usage Examples

### Example 1: Quick Test Run

```python
from preprocessing import PreprocessingConfig
from modeling import ModelConfig, train_models

preprocessing_config = PreprocessingConfig(
    debug=True,  # Use 10k rows for quick test
    num_rows=10000
)

model_config = ModelConfig(
    model_name="lgbm",
    n_trials=20,
    use_feature_selection=True,
    n_features_to_select=100
)

results, data = train_models(
    model_names=["lgbm"],
    preprocessing_config=preprocessing_config,
    model_config=model_config
)
```

### Example 2: Production Run with Feature Selection

```python
preprocessing_config = PreprocessingConfig(
    debug=False,
    validation_correlation_threshold=0.82,
    validation_variance_threshold=0.03
)

model_config = ModelConfig(
    model_name="lgbm",
    n_trials=100,
    use_feature_selection=True,
    n_features_to_select=200,
    feature_selection_method="lightgbm"
)

results, data = train_models(
    model_names=["lgbm"],
    preprocessing_config=preprocessing_config,
    model_config=model_config
)
```

### Example 3: Compare Multiple Approaches

```python
from test_feature_selection import test_feature_counts

# Test different feature counts
results = test_feature_counts(
    feature_counts=[50, 100, 150, 200, 300, None],
    n_trials_per_config=3
)

# Check the results
print(results)
# View visualization: feature_selection_analysis.png
```

---

## Interpreting Results

After running `test_feature_selection.py`, you'll get:

### CSV Output (`feature_selection_comparison.csv`)

Columns:
- `n_features`: Number of features used
- `mean_train_time`: Average training time
- `mean_auc`: Average AUC-ROC score
- `speedup`: Training speedup vs baseline
- `auc_retention`: Performance retention percentage

### Visualization (`feature_selection_analysis.png`)

4 plots showing:
1. Training time vs feature count
2. Model performance vs feature count
3. Speedup factor by feature count
4. Performance vs speed trade-off scatter plot

### Console Recommendations

The script automatically recommends:
- **Best config with ≥99% performance**: Minimal performance loss
- **Fastest config with ≥95% performance**: Good speed/performance balance
- **Minimum features for ≥90% performance**: Maximum speed

---

## Tips & Best Practices

### 1. Start with Analysis
Always run `test_feature_selection.py` first to understand your data's characteristics.

### 2. Iterative Approach
- Start with many features for baseline
- Gradually reduce and measure impact
- Find the sweet spot for your use case

### 3. Different Models, Different Needs
- **LightGBM/XGBoost**: Handle many features well, can use 200-300
- **Logistic Regression**: Benefits more from fewer features, use 100-150
- **Random Forest**: Slower with many features, use 150-200

### 4. Consider Your Goals
- **Accuracy priority**: Use 200-300 features (99%+ retention)
- **Speed priority**: Use 100-150 features (95%+ retention)
- **Quick experiments**: Use 50-100 features (90%+ retention)

### 5. Monitor MLflow
All feature selection is logged to MLflow:
- Feature selection method
- Number of features selected
- List of selected features (CSV artifact)
- Performance metrics

---

## Troubleshooting

### Issue: Training still too slow

**Solutions**:
1. Reduce `n_features_to_select` further
2. Use `debug=True` with subset of data
3. Reduce `n_trials` in model config
4. Use simpler model (LogisticRegression vs XGBoost)

### Issue: Performance drop too large

**Solutions**:
1. Increase `n_features_to_select`
2. Use less aggressive preprocessing thresholds
3. Try different selection method ('mutual_info' vs 'lightgbm')
4. Check feature_importances to ensure important features included

### Issue: Feature selection taking too long

**Solutions**:
1. Selection model should be fast (<1 minute for 500 features)
2. If slow, reduce data size during selection
3. Use 'correlation' method instead of 'lightgbm' for faster selection

---

## Next Steps

1. **Run the analysis**:
   ```bash
   python test_feature_selection.py
   ```

2. **Review results**:
   - Check `feature_selection_comparison.csv`
   - View `feature_selection_analysis.png`
   - Read console recommendations

3. **Choose your approach**:
   - Use `example_fast_training.py` as template
   - Adjust parameters based on analysis
   - Run full training

4. **Monitor in MLflow**:
   ```bash
   mlflow ui
   ```

5. **Iterate**:
   - Compare runs with different feature counts
   - Find optimal balance for your use case
   - Lock in configuration for production

---

## Summary

Feature reduction without PCA gives you:
- ✅ **Faster training** (3-10x speedup possible)
- ✅ **Interpretable features** (original feature names preserved)
- ✅ **Minimal performance loss** (95-100% performance retention)
- ✅ **Full control** (choose exact number of features)
- ✅ **Better understanding** (know which features matter most)

**Recommended starting point**: 200 features with combined approach (preprocessing + selection)
