# ===== COMPLETE ML NOTEBOOK WITH ADDITIONAL CHARTS =====
# importing necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.ensemble import AdaBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
# !pip install catboost
import catboost as cb

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
# !pip install scikeras
from sklearn.inspection import permutation_importance

from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

import shap
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import learning_curve
from math import pi

# ===== STORE MODEL PREDICTIONS =====
# Initialize dictionaries to store predictions and models
model_predictions = {
    'train': {},
    'test': {}
}
trained_models = {}

# loading data
dataset = pd.read_csv("FRC_Data07.csv")

# Viewing first few rows of the dataset
print("Dataset shape:", dataset.shape)
print("\nFirst few rows:")
print(dataset.head())

# statistical description
print("\nStatistical description:")
print(dataset.describe())

# Specify the target column
target_column = 'Compressive Strength (Mpa)'

# remove unnecessary columns
unwanted_columns = ['SI No.', 'Refarance', 'Sample ID/ Name', 'Type of Recycled Aggregate (Glass/Ceramic)','Percent of Recycled Aggregate (%)', 'Time  (Days)', 'Tensile Strength (Mpa)', 'Modulus of Elesticity (Gpa)']
dataset.drop(unwanted_columns, axis=1, inplace=True)

# Viewing first few rows of the dataset after Encoding
print("\nDataset after removing unwanted columns:")
print(dataset.head())

# List all non-numerical columns
non_numerical_columns = dataset.select_dtypes(exclude=['number']).columns.tolist()
print("\nNon-numerical columns:")
print(non_numerical_columns)

# encoding categorical variables in the dataset
for column in non_numerical_columns:
    le = LabelEncoder()
    dataset[column] = le.fit_transform(dataset[column])

# showing modified columns
if non_numerical_columns:
    print("\nEncoded categorical columns:")
    print(dataset[non_numerical_columns].head())

# Compute correlation matrix
corr = dataset.corr()

# Set up the figure
fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

# Normalize values for size and color
size_scale = 1200
norm = plt.Normalize(-1, 1)
cmap = sns.color_palette("YlGnBu", as_cmap=True)

# === 1. Set ash background with white gridlines ===
for i in range(len(corr)):
    for j in range(len(corr)):
        if i >= j:  # Lower triangle + diagonal
            ax.add_patch(plt.Rectangle(
                (j - 0.5, i - 0.5), 1, 1,
                facecolor='#d3d3d3',
                edgecolor='white',
                linewidth=1.0  # White gridlines
            ))

# === 2. Plot correlation circles ===
for i in range(len(corr)):
    for j in range(len(corr)):
        if i >= j:
            coef = corr.iloc[i, j]
            size = np.abs(coef) * size_scale
            color = cmap(norm(coef))
            edge_color = 'black' if i == j else 'gray'
            ax.scatter(j, i, s=size, color=color, alpha=0.9, edgecolors=edge_color, linewidth=0.6)

# === 3. Axis labels ===
labels = corr.columns
ax.set_xticks(np.arange(len(labels)))
ax.set_yticks(np.arange(len(labels)))
ax.set_xticklabels(labels, rotation=90, ha='right', fontsize=10)
ax.set_yticklabels(labels, fontsize=10)

# === 4. Colorbar ===
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, fraction=0.045, pad=0.04)
cbar.set_label('Pearson Correlation Coefficient', fontsize=10)

# === 5. Final formatting ===
ax.set_title('Correlation Matrix (Heat Map of the Input Variables)', fontsize=12, fontweight='bold', pad=15)
ax.set_xlim(-0.5, len(corr)-0.5)
ax.set_ylim(len(corr)-0.5, -0.5)
ax.set_aspect('equal')
ax.tick_params(left=False, bottom=False)
sns.despine(left=True, bottom=True)
plt.tight_layout()
plt.show()

# Define Independent and Dependent Variables
# spliting feature columns  and target column
x = dataset[['Temperature (°C )',
             'Water Cement Ratio',
             'Amount of  Binder  (kg/m3)',
             'Amount of Fine Aggregate  (kg/m3)',
             'Amount of Coarse Aggregate (kg/m3)',
             'Amount of Recycled Aggregate (kg/m3)',]]
y = dataset[target_column]

# Loop over each feature in the DataFrame x
with plt.style.context(('ggplot')):
    for col in x.columns:
        fig, ax = plt.subplots(figsize=(6, 4))

        # Keep outer area white and only plot area light ash
        ax.set_facecolor('#f2f2f2')  # light ash for plot area only
        ax.grid(True)

        # Axis labels
        ax.set_xlabel(col, fontsize=12)
        ax.set_ylabel(target_column, fontsize=12)

        # Scatter plot with blue points
        ax.scatter(x[col], y, c='blue', s=12, alpha=0.2, edgecolors='k')

        # Add correlation in the title if numeric
        if np.issubdtype(x[col].dtype, np.number):
            corr = np.corrcoef(x[col], y)[0, 1]
            ax.set_title(f"{col} vs {target_column}\nPearson Correlation = {corr:.2f}", fontsize=14)
        else:
            ax.set_title(f"{col} vs {target_column}", fontsize=14)

        plt.tight_layout()
        plt.show()

# frequency of each Feature
plt.close('all')  # Close previous figures to prevent overlap

for col in x.columns:
    if np.issubdtype(x[col].dtype, np.number):  # Check if the column is numerical
        value_counts, bin_edges = np.histogram(x[col], bins=10)  # Create bins
        categories = [f"{round(bin_edges[i], 2)} - {round(bin_edges[i+1], 2)}" for i in range(len(bin_edges)-1)]
    else:
        value_counts = x[col].value_counts()
        categories = value_counts.index

    # Limit to top 20 categories for categorical data
    if len(categories) > 20:
        categories = categories[:20]
        value_counts = value_counts[:20]

    # Dynamic figure width based on the number of categories
    fig_width = min(18, max(12, len(categories) * 0.5))
    plt.figure(figsize=(fig_width, 12))

    # Plot bar chart
    plt.bar(categories, value_counts, color='skyblue', edgecolor='black', alpha=0.8)

    plt.title(f'Bar Diagram of Feature: {col}', fontsize=14)
    plt.xlabel(f'Feature: {col}', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)

    # Rotate x-ticks dynamically for readability
    plt.xticks(rotation=90 if len(categories) > 10 else 0, ha='right')

    plt.grid(axis='y', linestyle='--', alpha=0.8)
    plt.tight_layout()
    plt.show()

# Function to prepare labels and bin counts
def prepare_distribution_data(series, bins=5):
    if np.issubdtype(series.dtype, np.number):
        counts, bin_edges = np.histogram(series.dropna(), bins=bins)
        labels = [f"{int(bin_edges[i])}" for i in range(len(bin_edges)-1)]
    else:
        counts = series.value_counts().sort_values(ascending=False)
        labels = counts.index.astype(str)
        if len(labels) > bins:
            counts = counts[:bins]
            labels = labels[:bins]
    return labels, counts

# Feature distribution plot
plt.close('all')
fig, ax = plt.subplots(figsize=(14, 8))
features = list(x.columns)
num_features = len(features)

# Define y locations
y_ticks = np.arange(len(features)) * 1.8
ax.set_yticks(y_ticks)
ax.set_yticklabels([f'{feature}' for feature in features], fontsize=12)
ax.invert_yaxis()

# Use a soft pastel colormap for aesthetic similarity
colors = [
    '#a6cee3', '#1f78b4', '#b2df8a', '#33a02c',
    '#fb9a99', '#e31a1c', '#fdbf6f', '#ff7f00',
    '#cab2d6', '#6a3d9a'
]

# Loop through features and plot bars
for i, col in enumerate(features):
    labels, counts = prepare_distribution_data(x[col], bins=5)
    total = counts.sum()
    left = 0

    for j, (label, count) in enumerate(zip(labels, counts)):
        width = count
        ax.barh(y_ticks[i], width, left=left, color=colors[j % len(colors)], edgecolor='white', height=0.9)

        # Text label inside bar
        if count > 0:
            ax.text(left + width / 2, y_ticks[i], f"{count}", ha='center', va='center', fontsize=10, color='black')
        left += width

    # Sum label at right end
    ax.text(left + 5, y_ticks[i], f"{total}", va='center', ha='left', fontsize=10, color='black', fontweight='bold')

# Axis formatting
ax.set_xlabel('# Specimens', fontsize=13)
ax.set_xlim(0, x.shape[0] * 1.15)  # Add margin
ax.grid(axis='x', linestyle='--', alpha=0.5)
plt.title('Feature Distribution Across Specimens', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()

# splitting the dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

# Data cleaning and scaling
from sklearn.preprocessing import StandardScaler

# Ensure y is a DataFrame
if isinstance(y, pd.Series):
    y = y.to_frame()

# === Step 1: Combine X and y for joint cleaning ===
data = pd.concat([x, y], axis=1)

# === Step 2: Replace Missing Values (NaNs) with Column-wise Mean ===
data_filled = data.fillna(data.mean())

# === Step 4: Split Back into X and y ===
x_cleaned = data_filled[x.columns]
y_cleaned = data_filled[y.columns]

# === Step 5: Standardize Features (X) and Target (y) ===
scaler_x = StandardScaler()
x_scaled = scaler_x.fit_transform(x_cleaned)

scaler_y = StandardScaler()
y_scaled = scaler_y.fit_transform(y_cleaned.values.reshape(-1, 1))

# === Final Cleaned & Scaled Data ===
x_scaled_df = pd.DataFrame(x_scaled, columns=x.columns)
y_scaled_series = pd.Series(y_scaled.flatten(), name=y.columns[0])

# List of models
models = [
    "Linear Regression (LR)",
    "Ridge Regression (RR)",
    "Lasso Regression (LR)",
    "K-Nearest Neighbors (KNN)",
    "Decision Tree (DT)",
    "Random Forest Regression (RFR)",
    "Support Vector Regression (SVR)",
    "AdaBoost (AB)",
    "Gradient Boost (GB)",
    "Voting Regressor (VR)",
    "Gaussian Process Regression (GPR)",
    "Artificial Neural Network (ANN)",
    "XG Boost (XGB)",
    "CatBoost (CB)"
]

# Metrics
metrics = [
    "Coefficient of Determination (R²)",
    "Adjusted R²",
    "Mean Square Error (MSE)",
    "Root Mean Square Error (RMSE)",
    "Mean Absolute Error (MAE)",
    "Mean Absolute Relative Error (MARE)",
    "Mean Square Relative Error (MSRE)",
    "Relative Mean Square Root Error (RMSRE)",
    "Relative Root Mean Square Error (RRMSE %)",
    "Mean Bias Error (MBE)",
    "Max Absolute Relative Error (reMAX)",
    "Standard Deviation (SD)",
    "t-Statistic (t-stat)",
    "Uncertainty at 95% (U95)"
]

# Initialize results DataFrame
results_df = pd.DataFrame(columns=metrics, index=models)

# ===== HELPER FUNCTION TO CALCULATE AND STORE METRICS =====
def calculate_and_store_metrics(model, model_name, x_train, x_test, y_train, y_test):
    """Calculate metrics and store predictions for a trained model"""
    
    # Make predictions
    y_pred_train = model.predict(x_train)
    y_pred_test = model.predict(x_test)
    
    # Store predictions
    model_predictions['train'][model_name] = y_pred_train
    model_predictions['test'][model_name] = y_pred_test
    
    # Store trained model
    trained_models[model_name] = model
    
    # Calculate metrics on test set
    r2 = r2_score(y_test, y_pred_test)
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred_test)

    n = len(y_test)
    p = x_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    mare = np.mean(np.abs((y_test - y_pred_test) / y_test))
    msre = np.mean(((y_test - y_pred_test) / y_test) ** 2)
    rmsre = np.sqrt(msre)
    rrmse = (rmse / np.mean(y_test)) * 100

    mbe = np.mean(y_pred_test - y_test)
    ermax = np.max(np.abs((y_test - y_pred_test) / y_test))
    sd = np.std(y_test - y_pred_test)

    errors = y_test - y_pred_test
    t_stat = np.mean(errors) / (np.std(errors, ddof=1) / np.sqrt(n))
    U_95 = 1.96 * np.std(errors, ddof=1) / np.sqrt(n)

    # Store results
    results_df.loc[model_name] = [r2, adj_r2, mse, rmse, mae,
                                  mare, msre, rmsre, rrmse, mbe,
                                  ermax, sd, t_stat, U_95]
    
    # Print results
    print(f"\n=== {model_name} Results ===")
    print(f"R²: {r2:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    
    return y_pred_train, y_pred_test

# ===== 1. LINEAR REGRESSION =====
print("Training Linear Regression...")
model = LinearRegression()
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Linear Regression (LR)", x_train, x_test, y_train, y_test)

# ===== 2. RIDGE REGRESSION =====
print("Training Ridge Regression...")
model = Ridge(alpha=1.0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Ridge Regression (RR)", x_train, x_test, y_train, y_test)

# ===== 3. LASSO REGRESSION =====
print("Training Lasso Regression...")
model = Lasso(alpha=1.0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Lasso Regression (LR)", x_train, x_test, y_train, y_test)

# ===== 4. K-NEAREST NEIGHBORS =====
print("Training K-Nearest Neighbors...")
model = KNeighborsRegressor(n_neighbors=5)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "K-Nearest Neighbors (KNN)", x_train, x_test, y_train, y_test)

# ===== 5. DECISION TREE =====
print("Training Decision Tree...")
model = DecisionTreeRegressor(random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Decision Tree (DT)", x_train, x_test, y_train, y_test)

# ===== 6. RANDOM FOREST =====
print("Training Random Forest...")
model = RandomForestRegressor(n_estimators=100, random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Random Forest Regression (RFR)", x_train, x_test, y_train, y_test)

# ===== 7. SUPPORT VECTOR REGRESSION =====
print("Training Support Vector Regression...")
model = SVR(kernel='rbf')
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Support Vector Regression (SVR)", x_train, x_test, y_train, y_test)

# ===== 8. ADABOOST =====
print("Training AdaBoost...")
model = AdaBoostRegressor(n_estimators=50, random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "AdaBoost (AB)", x_train, x_test, y_train, y_test)

# ===== 9. GRADIENT BOOSTING =====
print("Training Gradient Boosting...")
model = GradientBoostingRegressor(n_estimators=50, random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Gradient Boost (GB)", x_train, x_test, y_train, y_test)

# ===== 10. VOTING REGRESSOR =====
print("Training Voting Regressor...")
model1 = GradientBoostingRegressor(n_estimators=50, random_state=0)
model2 = AdaBoostRegressor(n_estimators=50, random_state=0)
model3 = Ridge()
model = VotingRegressor(estimators=[('gb', model1), ('ada', model2), ('ridge', model3)])
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Voting Regressor (VR)", x_train, x_test, y_train, y_test)

# ===== 11. GAUSSIAN PROCESS =====
print("Training Gaussian Process...")
kernel = C(1.0, (1e-2, 1e2)) * RBF(1.0, (1e-2, 1e2))
model = GaussianProcessRegressor(kernel=kernel, random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Gaussian Process Regression (GPR)", x_train, x_test, y_train, y_test)

# ===== 12. ARTIFICIAL NEURAL NETWORK =====
print("Training Artificial Neural Network...")
model = MLPRegressor(hidden_layer_sizes=(100, 50), activation='relu', solver='adam', max_iter=500, random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "Artificial Neural Network (ANN)", x_train, x_test, y_train, y_test)

# ===== 13. XGBOOST =====
print("Training XGBoost...")
model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "XG Boost (XGB)", x_train, x_test, y_train, y_test)

# ===== 14. CATBOOST =====
print("Training CatBoost...")
model = cb.CatBoostRegressor(iterations=100, learning_rate=0.1, depth=6, random_state=0, verbose=0)
model.fit(x_train, y_train)
y_pred_train, y_pred_test = calculate_and_store_metrics(model, "CatBoost (CB)", x_train, x_test, y_train, y_test)

# ===== RESULTS SUMMARY =====
print("\n" + "="*80)
print("MODEL TRAINING COMPLETE - RESULTS SUMMARY")
print("="*80)
print("Top 5 models by R² score:")
top_models = results_df.sort_values('Coefficient of Determination (R²)', ascending=False).head(5)
print(top_models[['Coefficient of Determination (R²)', 'Root Mean Square Error (RMSE)', 'Mean Absolute Error (MAE)']])
print("="*80)

# ===== ADDITIONAL CHARTS AND ANALYSIS =====

# ===== 1. REC (REGRESSION ERROR CHARACTERISTIC) CURVES =====
def create_rec_curves():
    """Create REC curves for training and testing datasets"""
    
    models_short_names = {
        'Linear Regression (LR)': 'LR',
        'Ridge Regression (RR)': 'RR',
        'Lasso Regression (LR)': 'Lasso', 
        'K-Nearest Neighbors (KNN)': 'KNN',
        'Decision Tree (DT)': 'DT',
        'Random Forest Regression (RFR)': 'RF',
        'Support Vector Regression (SVR)': 'SVR',
        'AdaBoost (AB)': 'AB',
        'Gradient Boost (GB)': 'GB',
        'Voting Regressor (VR)': 'VR',
        'Gaussian Process Regression (GPR)': 'GPR',
        'Artificial Neural Network (ANN)': 'ANN',
        'XG Boost (XGB)': 'XGB',
        'CatBoost (CB)': 'CB'
    }
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = plt.cm.tab20(np.linspace(0, 1, len(models_short_names)))
    epsilons = np.linspace(0, 1.5, 300)
    
    # Training dataset REC
    for i, (full_name, short_name) in enumerate(models_short_names.items()):
        if full_name in model_predictions['train']:
            errors = np.abs(np.array(y_train) - np.array(model_predictions['train'][full_name]))
            accuracies = [(errors <= eps).mean() for eps in epsilons]
            ax1.plot(epsilons, accuracies, label=short_name, color=colors[i], linewidth=2)
    
    ax1.set_xlabel("Absolute Deviation", fontsize=12)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title("(a)", fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)
    ax1.set_xlim(0, 1.6)
    ax1.set_ylim(0, 1.0)
    
    # Testing dataset REC
    for i, (full_name, short_name) in enumerate(models_short_names.items()):
        if full_name in model_predictions['test']:
            errors = np.abs(np.array(y_test) - np.array(model_predictions['test'][full_name]))
            accuracies = [(errors <= eps).mean() for eps in epsilons]
            ax2.plot(epsilons, accuracies, label=short_name, color=colors[i], linewidth=2)
    
    ax2.set_xlabel("Absolute Deviation", fontsize=12)
    ax2.set_ylabel("Accuracy", fontsize=12)
    ax2.set_title("(b)", fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, ncol=2)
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
        'Linear Regression (LR)': {'symbol': '+', 'color': 'blue', 'short': 'LR'},
        'Ridge Regression (RR)': {'symbol': 'o', 'color': 'red', 'short': 'RR'},
        'Lasso Regression (LR)': {'symbol': '*', 'color': 'green', 'short': 'Lasso'},
        'K-Nearest Neighbors (KNN)': {'symbol': 'x', 'color': 'purple', 'short': 'KNN'},
        'Support Vector Regression (SVR)': {'symbol': 'D', 'color': 'blue', 'short': 'SVR'},
        'Decision Tree (DT)': {'symbol': '^', 'color': 'green', 'short': 'DT'},
        'Random Forest Regression (RFR)': {'symbol': 'v', 'color': 'blue', 'short': 'RF'},
        'XG Boost (XGB)': {'symbol': 's', 'color': 'blue', 'short': 'XB'},
        'AdaBoost (AB)': {'symbol': 'o', 'color': 'blue', 'short': 'AB'},
        'CatBoost (CB)': {'symbol': '+', 'color': 'red', 'short': 'CB'},
        'Artificial Neural Network (ANN)': {'symbol': 'o', 'color': 'red', 'short': 'ANN'}
    }
    
    # Calculate statistics for each model
    std_obs = np.std(y_test)
    
    model_stats = {}
    for model_name, info in models_info.items():
        if model_name in model_predictions['test']:
            y_pred = model_predictions['test'][model_name]
            correlation = np.corrcoef(y_test, y_pred)[0, 1]
            std_pred = np.std(y_pred)
            
            model_stats[model_name] = {
                'correlation': correlation,
                'std_ratio': std_pred / std_obs,
                'info': info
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
        
        info = stats['info']
        ax.plot(theta, r, info['symbol'], color=info['color'], markersize=8, 
                markeredgecolor='black', markeredgewidth=1, label=info['short'])
    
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
    ax.set_title('Fig. 12. Taylor diagram showing models performance in predicting the bearing strength', 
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
        
        # Get predictions for this model
        if model_name in model_predictions['test']:
            y_pred_plot = model_predictions['test'][model_name]
        else:
            # Fallback to last trained model if specific model not found
            y_pred_plot = list(model_predictions['test'].values())[-1]
        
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
        ax.set_ylim(0, max(max(y_test), max(y_pred_plot)) * 1.1)
        ax.set_xlim(0, len(y_test))
        
        # Add model name as text annotation
        ax.text(0.02, 0.95, model_name, transform=ax.transAxes, fontsize=11, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.show()

# ===== POLAR CHARTS FOR MODEL COMPARISON =====
def create_polar_charts():
    """Create polar charts for feature distribution and model comparison"""
    
    # === PART 1: Feature Distribution Polar Charts ===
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

# ===== EXECUTE ALL ADDITIONAL CHARTS =====
print("\n" + "="*80)
print("CREATING ADDITIONAL CHARTS AND VISUALIZATIONS")
print("="*80)

print("Creating REC Curves...")
create_rec_curves()

print("Creating Taylor Diagram...")
create_taylor_diagram()

print("Creating Stacked Bar Chart...")
create_stacked_bar_chart()

print("Creating Actual vs Predicted Plots...")
create_actual_vs_predicted_plots()

print("Creating Polar Charts...")
create_polar_charts()

print("\n" + "="*80)
print("ALL CHARTS CREATED SUCCESSFULLY!")
print("="*80)

# ===== FINAL MODEL COMPARISON SUMMARY =====
print("\nFINAL MODEL PERFORMANCE SUMMARY:")
print("-" * 60)
print("TOP 5 MODELS BY R² SCORE:")
top_5 = results_df.sort_values('Coefficient of Determination (R²)', ascending=False).head(5)
for i, (model, row) in enumerate(top_5.iterrows(), 1):
    print(f"{i}. {model}: R² = {row['Coefficient of Determination (R²)']:.4f}, RMSE = {row['Root Mean Square Error (RMSE)']:.4f}")

print("\nMODEL PREDICTIONS STORED FOR:")
print("Training set:", list(model_predictions['train'].keys()))
print("Test set:", list(model_predictions['test'].keys()))

print("\nNotebook execution completed successfully!")