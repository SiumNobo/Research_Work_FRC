# ===== ADDITIONAL CHARTS FOR MODEL COMPARISON =====
# Add this code at the very end after all models are trained

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from math import pi
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ===== 1. REC (Regression Error Characteristic) CURVES =====
def create_rec_curves():
    """Create REC curves for training and testing datasets"""
    
    # You'll need to store predictions from all your models
    # Modify this section based on your actual model predictions
    models_dict = {
        'LR': 'Linear Regression (LR)',
        'RR': 'Ridge Regression (RR)', 
        'Lasso': 'Lasso Regression (LR)',
        'SVR': 'Support Vector Regression (SVR)',
        'KNN': 'K-Nearest Neighbors (KNN)',
        'ANN': 'Artificial Neural Network (ANN)',
        'DT': 'Decision Tree (DT)',
        'RF': 'Random Forest Regression (RFR)',
        'CB': 'CatBoost (CB)',
        'GB': 'Gradient Boost (GB)',
        'AB': 'AdaBoost (AB)',
        'VR': 'Voting Regressor (VR)',
        'XB': 'XG Boost (XGB)'
    }
    
    # For demonstration, I'll use the last trained model's predictions
    # You should replace this with actual predictions from each model
    
    # Generate sample predictions for all models (replace with your actual predictions)
    y_preds_train = {}
    y_preds_test = {}
    
    # You would replace this section with your actual model predictions
    for short_name, full_name in models_dict.items():
        # This is a placeholder - replace with actual predictions
        if short_name == 'XB':  # Use your last trained model as example
            y_preds_train[short_name] = model.predict(x_train)
            y_preds_test[short_name] = model.predict(x_test)
        else:
            # For other models, you'd need to retrain or store predictions
            # This is just for demonstration
            noise = np.random.normal(0, 0.1, len(y_test))
            y_preds_test[short_name] = model.predict(x_test) + noise
            y_preds_train[short_name] = model.predict(x_train) + noise[:len(y_train)]
    
    # Plot REC curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Define colors for each model
    colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))
    
    epsilons = np.linspace(0, 1.5, 300)
    
    # Training dataset REC
    for i, (short_name, full_name) in enumerate(models_dict.items()):
        if short_name in y_preds_train:
            errors = np.abs(np.array(y_train) - np.array(y_preds_train[short_name]))
            accuracies = [(errors <= eps).mean() for eps in epsilons]
            ax1.plot(epsilons, accuracies, label=short_name, color=colors[i], linewidth=2)
    
    ax1.set_xlabel("Absolute Deviation", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("(a)", fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    ax1.set_xlim(0, 1.6)
    ax1.set_ylim(0, 1.0)
    
    # Testing dataset REC
    for i, (short_name, full_name) in enumerate(models_dict.items()):
        if short_name in y_preds_test:
            errors = np.abs(np.array(y_test) - np.array(y_preds_test[short_name]))
            accuracies = [(errors <= eps).mean() for eps in epsilons]
            ax2.plot(epsilons, accuracies, label=short_name, color=colors[i], linewidth=2)
    
    ax2.set_xlabel("Absolute Deviation", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("(b)", fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    ax2.set_xlim(0, 1.6)
    ax2.set_ylim(0, 1.0)
    
    plt.suptitle("Fig. 5. REC curve for (a) Training dataset, (b) testing dataset.", fontsize=14, y=0.02)
    plt.tight_layout()
    plt.show()

# ===== 2. TAYLOR DIAGRAM =====
def create_taylor_diagram():
    """Create Taylor diagram showing model performance"""
    
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
    
    # Model symbols and colors
    models_info = {
        'LR': {'symbol': '+', 'color': 'blue'},
        'RR': {'symbol': 'o', 'color': 'red'},
        'Lasso': {'symbol': '*', 'color': 'green'},
        'KNN': {'symbol': 'x', 'color': 'purple'},
        'SVR': {'symbol': 'D', 'color': 'blue'},
        'DT': {'symbol': '^', 'color': 'green'},
        'RF': {'symbol': 'v', 'color': 'blue'},
        'XB': {'symbol': 's', 'color': 'blue'},
        'AB': {'symbol': 'o', 'color': 'blue'},
        'CB': {'symbol': '+', 'color': 'red'},
        'ANN': {'symbol': 'o', 'color': 'red'}
    }
    
    # Calculate statistics for each model
    std_obs = np.std(y_test)
    
    # Sample data - replace with your actual model statistics
    model_stats = {}
    for model_name in models_info.keys():
        # This is placeholder data - replace with your actual model predictions
        if model_name == 'XB':  # Use actual data for one model
            y_pred = model.predict(x_test)
            correlation = np.corrcoef(y_test, y_pred)[0, 1]
            std_pred = np.std(y_pred)
        else:
            # Placeholder values - replace with actual calculations
            correlation = np.random.uniform(0.7, 0.95)
            std_pred = np.random.uniform(0.2, 0.5)
        
        model_stats[model_name] = {
            'correlation': correlation,
            'std_ratio': std_pred / std_obs
        }
    
    # Plot correlation coefficient arcs
    corr_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    for corr in corr_levels:
        theta = np.arccos(corr)
        ax.plot([theta, theta], [0, 1], 'k--', alpha=0.3, linewidth=0.5)
        ax.text(theta, 1.05, f'{corr}', ha='center', va='bottom', fontsize=8)
    
    # Plot standard deviation circles
    std_levels = [0.2, 0.4, 0.6, 0.8, 1.0]
    theta_range = np.linspace(0, np.pi/2, 100)
    for std in std_levels:
        ax.plot(theta_range, [std]*len(theta_range), 'k--', alpha=0.3, linewidth=0.5)
    
    # Plot models
    for model_name, stats in model_stats.items():
        theta = np.arccos(stats['correlation'])
        r = stats['std_ratio']
        
        info = models_info.get(model_name, {'symbol': 'o', 'color': 'black'})
        ax.plot(theta, r, info['symbol'], color=info['color'], markersize=8, 
                markeredgecolor='black', markeredgewidth=1, label=model_name)
    
    # Reference point (observations)
    ax.plot(0, 1, 'ko', markersize=10, markerfacecolor='black', label='Reference')
    
    # Formatting
    ax.set_ylim(0, 1)
    ax.set_xlim(0, np.pi/2)
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(1)
    ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_rlabel_position(180)
    ax.grid(True)
    
    # Labels
    ax.set_xlabel('Standard Deviation', fontsize=12)
    ax.set_ylabel('Correlation Coefficient', fontsize=12)
    ax.set_title('Fig. 12. Taylor diagram showing models performance in predicting the bearing strength of b', 
                fontsize=12, pad=20)
    
    # Legend
    ax.legend(loc='center left', bbox_to_anchor=(1.2, 0.5))
    
    plt.tight_layout()
    plt.show()

# ===== 3. STACKED BAR CHART =====
def create_stacked_bar_chart():
    """Create stacked bar chart showing model performance metrics"""
    
    # Select key metrics for the chart
    metrics_for_chart = {
        'RMSE (test)': 'Root Mean Square Error (RMSE)',
        'R² (test)': 'Coefficient of Determination (R²)',
        'Adj R² (test)': 'Adjusted R²',
        'MAE (test)': 'Mean Absolute Error (MAE)'
    }
    
    # Get data for selected models
    selected_models = ['Linear Regression (LR)', 'Ridge Regression (RR)', 'Lasso Regression (LR)',
                      'K-Nearest Neighbors (KNN)', 'Support Vector Regression (SVR)', 'Decision Tree (DT)',
                      'Random Forest Regression (RFR)', 'XG Boost (XGB)', 'AdaBoost (AB)', 
                      'CatBoost (CB)', 'Artificial Neural Network (ANN)']
    
    # Create the plot data
    model_labels = ['LR', 'RR', 'Lasso', 'KNN', 'SVR', 'DT', 'RF', 'XB', 'AB', 'CB', 'ANN']
    
    # Extract values for each metric
    rmse_values = []
    r2_values = []
    adj_r2_values = []
    mae_values = []
    
    for model in selected_models:
        if model in results_df.index:
            rmse_values.append(results_df.loc[model, metrics_for_chart['RMSE (test)']])
            r2_values.append(results_df.loc[model, metrics_for_chart['R² (test)']])
            adj_r2_values.append(results_df.loc[model, metrics_for_chart['Adj R² (test)']])
            mae_values.append(results_df.loc[model, metrics_for_chart['MAE (test)']])
    
    # Create stacked bar chart
    fig, ax = plt.subplots(figsize=(12, 8))
    
    x = np.arange(len(model_labels))
    width = 0.6
    
    # Colors for each metric
    colors = ['lightcoral', 'skyblue', 'lightgreen', 'plum']
    
    # Create stacked bars
    p1 = ax.bar(x, rmse_values, width, label='RMSE (test)', color=colors[0])
    p2 = ax.bar(x, r2_values, width, bottom=rmse_values, label='R² (test)', color=colors[1])
    
    bottom2 = np.array(rmse_values) + np.array(r2_values)
    p3 = ax.bar(x, adj_r2_values, width, bottom=bottom2, label='Adj R² (test)', color=colors[2])
    
    bottom3 = bottom2 + np.array(adj_r2_values)
    p4 = ax.bar(x, mae_values, width, bottom=bottom3, label='MAE (test)', color=colors[3])
    
    # Add value labels on bars
    for i, (rmse, r2, adj_r2, mae) in enumerate(zip(rmse_values, r2_values, adj_r2_values, mae_values)):
        # RMSE label
        ax.text(i, rmse/2, f'{rmse:.2f}', ha='center', va='center', fontweight='bold', fontsize=10)
        # R² label
        ax.text(i, rmse + r2/2, f'{r2:.2f}', ha='center', va='center', fontweight='bold', fontsize=10)
        # Adj R² label
        ax.text(i, rmse + r2 + adj_r2/2, f'{adj_r2:.2f}', ha='center', va='center', fontweight='bold', fontsize=10)
        # MAE label
        ax.text(i, rmse + r2 + adj_r2 + mae/2, f'{mae:.2f}', ha='center', va='center', fontweight='bold', fontsize=10)
    
    ax.set_xticks(x)
    ax.set_xticklabels(model_labels)
    ax.legend()
    ax.set_title('Fig. 7. Performance evaluation of developed models for a) training data, and b) testing data.', 
                fontsize=12, pad=20)
    
    plt.tight_layout()
    plt.show()

# ===== 4. ACTUAL VS PREDICTED CAPACITY PLOTS =====
def create_actual_vs_predicted_plots():
    """Create actual vs predicted capacity plots for multiple models"""
    
    # Select 3 models for comparison
    model_names = ['Linear Regression (LR)', 'Random Forest Regression (RFR)', 'XG Boost (XGB)']
    colors = ['orange', 'green', 'orange']  # Colors for predicted values
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    
    for idx, (model_name, color) in enumerate(zip(model_names, colors)):
        ax = axes[idx]
        
        # For demonstration, using the last trained model's predictions
        # You should replace this with actual predictions from each specific model
        if model_name == 'XG Boost (XGB)':
            y_pred_plot = model.predict(x_test)
        else:
            # Placeholder - replace with actual model predictions
            y_pred_plot = model.predict(x_test) + np.random.normal(0, 0.2, len(y_test))
        
        # Create experiment numbers
        experiment_numbers = range(len(y_test))
        
        # Plot actual capacity (blue dots)
        ax.scatter(experiment_numbers, y_test, color='blue', alpha=0.7, s=20, label='Actual Capacity')
        
        # Plot predicted capacity (colored dots)
        ax.scatter(experiment_numbers, y_pred_plot, color=color, alpha=0.7, s=20, label='Predicted Capacity')
        
        # Formatting
        ax.set_xlabel('Number of Experiments', fontsize=12)
        ax.set_ylabel('Shear Capacity (kPa)', fontsize=12)
        ax.set_title(f'({chr(97+idx)})', fontsize=14, fontweight='bold', loc='left')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 15)
        ax.set_xlim(0, len(y_test))
        
        # Add model name as text annotation
        ax.text(0.02, 0.95, model_name, transform=ax.transAxes, fontsize=11, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()

# ===== EXECUTE ALL CHARTS =====
print("Creating REC Curves...")
create_rec_curves()

print("Creating Taylor Diagram...")
create_taylor_diagram()

print("Creating Stacked Bar Chart...")
create_stacked_bar_chart()

print("Creating Actual vs Predicted Plots...")
create_actual_vs_predicted_plots()

print("All additional charts created successfully!")