# ===== POLAR CHARTS FOR MODEL COMPARISON =====
# Add this code at the very end after all models are trained

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from math import pi

# === PART 1: Feature Distribution Polar Charts ===
# Create three polar charts showing feature distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 5), subplot_kw=dict(projection='polar'))

# Define the categories/features for the radar chart
categories = ['Temperature\n(°C)', 'W/C Ratio', 'Binder\n(kg/m³)', 'Fine Agg.\n(kg/m³)', 
              'Coarse Agg.\n(kg/m³)', 'Recycled Agg.\n(kg/m³)', 'Comp. Strength\n(MPa)']

N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]  # Complete the circle

# Chart (a) - Training data distribution (Green)
values_a = []
for col in x_train.columns:
    values_a.append(np.mean(x_train[col]) / np.max(x_train[col]))
values_a.append(np.mean(y_train) / np.max(y_train))  # Add target variable
values_a += values_a[:1]  # Complete the circle

axes[0].plot(angles, values_a, 'o-', linewidth=2, label='Training Data', color='darkgreen')
axes[0].fill(angles, values_a, alpha=0.25, color='green')
axes[0].set_xticks(angles[:-1])
axes[0].set_xticklabels(categories, fontsize=10)
axes[0].set_ylim(0, 1)
axes[0].set_title('(a)', fontsize=14, fontweight='bold', pad=20)
axes[0].grid(True)

# Chart (b) - Testing data distribution (Blue)  
values_b = []
for col in x_test.columns:
    values_b.append(np.mean(x_test[col]) / np.max(x_test[col]))
values_b.append(np.mean(y_test) / np.max(y_test))  # Add target variable
values_b += values_b[:1]  # Complete the circle

axes[1].plot(angles, values_b, 'o-', linewidth=2, label='Testing Data', color='darkblue')
axes[1].fill(angles, values_b, alpha=0.25, color='blue')
axes[1].set_xticks(angles[:-1])
axes[1].set_xticklabels(categories, fontsize=10)
axes[1].set_ylim(0, 1)
axes[1].set_title('(b)', fontsize=14, fontweight='bold', pad=20)
axes[1].grid(True)

# Chart (c) - Feature correlation with target (Red)
values_c = []
for col in x.columns:
    corr_val = abs(np.corrcoef(x[col], y)[0, 1])
    values_c.append(corr_val)
values_c.append(1.0)  # Perfect correlation for target with itself
values_c += values_c[:1]  # Complete the circle

axes[2].plot(angles, values_c, 'o-', linewidth=2, label='Feature Correlation', color='darkred')
axes[2].fill(angles, values_c, alpha=0.25, color='red')
axes[2].set_xticks(angles[:-1])
axes[2].set_xticklabels(categories, fontsize=10)
axes[2].set_ylim(0, 1)
axes[2].set_title('(c)', fontsize=14, fontweight='bold', pad=20)
axes[2].grid(True)

# Add radial labels
for ax in axes:
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
    ax.tick_params(axis='y', labelsize=8)

plt.tight_layout()
plt.show()

# === PART 2: Model Performance Comparison Polar Charts ===
# Select 3 models to compare (you can change these)
model_1 = "Linear Regression (LR)"
model_2 = "Random Forest Regression (RFR)" 
model_3 = "XG Boost (XGB)"

# Define which metrics to show in radar chart (choose 6 key metrics)
radar_metrics = ['Coefficient of Determination (R²)', 'Adjusted R²', 'Mean Absolute Error (MAE)', 
                'Mean Absolute Relative Error (MARE)', 'Mean Bias Error (MBE)', 'Standard Deviation (SD)']

# Function to normalize metrics for radar chart (0-1 scale)
def normalize_for_radar(df, metrics):
    normalized = df[metrics].copy()
    
    # For R² and Adjusted R² - already 0-1, keep as is (higher is better)
    # For error metrics (MAE, MARE, MBE, SD) - invert so higher is better on chart
    error_metrics = ['Mean Absolute Error (MAE)', 'Mean Absolute Relative Error (MARE)', 
                    'Mean Bias Error (MBE)', 'Standard Deviation (SD)']
    
    for metric in metrics:
        if metric in error_metrics:
            max_val = df[metric].max()
            min_val = df[metric].min()
            # Normalize and invert (1 = best performance, 0 = worst)
            if max_val != min_val:
                normalized[metric] = 1 - ((df[metric] - min_val) / (max_val - min_val))
            else:
                normalized[metric] = 1.0
    
    return normalized

# Get normalized values for the three selected models
normalized_df = normalize_for_radar(results_df, radar_metrics)

performance_values_a = normalized_df.loc[model_1, radar_metrics].values.tolist()
performance_values_a += performance_values_a[:1]  # Complete the circle

performance_values_b = normalized_df.loc[model_2, radar_metrics].values.tolist()
performance_values_b += performance_values_b[:1]  # Complete the circle

performance_values_c = normalized_df.loc[model_3, radar_metrics].values.tolist()
performance_values_c += performance_values_c[:1]  # Complete the circle

# Create performance comparison charts
fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5), subplot_kw=dict(projection='polar'))

# Define performance metrics for radar chart
metrics_categories = ['R²', 'Adj R²', 'MAE', 'MARE', 'MBE', 'SD']
N_metrics = len(metrics_categories)
angles_metrics = [n / float(N_metrics) * 2 * pi for n in range(N_metrics)]
angles_metrics += angles_metrics[:1]

# Plot the three performance charts
colors = ['green', 'blue', 'red']
titles = [f'(a) {model_1}', f'(b) {model_2}', f'(c) {model_3}']

for i, (ax, values, color, title) in enumerate(zip(axes2, 
                                                   [performance_values_a, performance_values_b, performance_values_c],
                                                   colors, titles)):
    ax.plot(angles_metrics, values, 'o-', linewidth=2, color=f'dark{color}')
    ax.fill(angles_metrics, values, alpha=0.25, color=color)
    ax.set_xticks(angles_metrics[:-1])
    ax.set_xticklabels(metrics_categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=20)
    ax.grid(True)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)

plt.tight_layout()
plt.show()

# === PART 3: Comprehensive Model Comparison ===
print("="*80)
print("MODEL PERFORMANCE SUMMARY")
print("="*80)
print("Top 3 models by R² score:")
top_models = results_df.sort_values('Coefficient of Determination (R²)', ascending=False).head(3)
print(top_models[['Coefficient of Determination (R²)', 'Adjusted R²', 'Root Mean Square Error (RMSE)']])
print("="*80)

# Optional: Create a single chart comparing all models on key metrics
fig3, ax3 = plt.subplots(figsize=(12, 8), subplot_kw=dict(projection='polar'))

key_metrics = ['Coefficient of Determination (R²)', 'Adjusted R²', 'Mean Absolute Error (MAE)']
angles_key = [n / float(len(key_metrics)) * 2 * pi for n in range(len(key_metrics))]
angles_key += angles_key[:1]

# Normalize key metrics for all models
normalized_key = normalize_for_radar(results_df, key_metrics)

# Plot top 5 models
colors_multi = ['red', 'blue', 'green', 'orange', 'purple']
top_5_models = results_df.sort_values('Coefficient of Determination (R²)', ascending=False).head(5)

for i, (model_name, _) in enumerate(top_5_models.iterrows()):
    values = normalized_key.loc[model_name, key_metrics].values.tolist()
    values += values[:1]
    
    ax3.plot(angles_key, values, 'o-', linewidth=2, label=model_name.split('(')[0].strip(), 
             color=colors_multi[i % len(colors_multi)])
    ax3.fill(angles_key, values, alpha=0.1, color=colors_multi[i % len(colors_multi)])

ax3.set_xticks(angles_key[:-1])
ax3.set_xticklabels([metric.split('(')[0].strip() for metric in key_metrics], fontsize=12)
ax3.set_ylim(0, 1)
ax3.set_title('Model Performance Comparison - Top 5 Models', fontsize=14, fontweight='bold', pad=20)
ax3.grid(True)
ax3.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

plt.tight_layout()
plt.show()

# Print actual values for selected models
print("ACTUAL METRIC VALUES FOR COMPARISON MODELS:")
print("-" * 60)
comparison_metrics = ['Coefficient of Determination (R²)', 'Adjusted R²', 'Root Mean Square Error (RMSE)', 
                     'Mean Absolute Error (MAE)', 'Mean Absolute Relative Error (MARE)']
comparison_models = [model_1, model_2, model_3]

for model in comparison_models:
    print(f"\n{model}:")
    for metric in comparison_metrics:
        print(f"  {metric}: {results_df.loc[model, metric]:.4f}")
print("-" * 60)