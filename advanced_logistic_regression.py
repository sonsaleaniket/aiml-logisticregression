# Advanced Logistic Regression for Student Pass/Fail Prediction
# This script uses a complex dataset with multiple features to predict student outcomes

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, 
                           roc_auc_score, roc_curve, precision_recall_curve, 
                           average_precision_score)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Create a more complex and realistic student dataset
def create_student_dataset(n_students=500):
    """
    Create a synthetic student dataset with multiple features
    """
    np.random.seed(42)
    
    # Generate study hours (1-15 hours per week)
    study_hours = np.random.normal(8, 3, n_students)
    study_hours = np.clip(study_hours, 1, 15)
    
    # Generate attendance percentage (60-100%)
    attendance = np.random.normal(85, 10, n_students)
    attendance = np.clip(attendance, 60, 100)
    
    # Generate previous semester GPA (1.0-4.0)
    previous_gpa = np.random.normal(2.8, 0.8, n_students)
    previous_gpa = np.clip(previous_gpa, 1.0, 4.0)
    
    # Generate number of assignments completed (0-10)
    assignments_completed = np.random.poisson(7, n_students)
    assignments_completed = np.clip(assignments_completed, 0, 10)
    
    # Generate midterm exam score (0-100)
    midterm_score = np.random.normal(75, 15, n_students)
    midterm_score = np.clip(midterm_score, 0, 100)
    
    # Generate participation score (0-100)
    participation = np.random.normal(80, 12, n_students)
    participation = np.clip(participation, 0, 100)
    
    # Generate study group participation (binary)
    study_group = np.random.choice([0, 1], n_students, p=[0.6, 0.4])
    
    # Generate extra credit attempts (0-5)
    extra_credit = np.random.poisson(2, n_students)
    extra_credit = np.clip(extra_credit, 0, 5)
    
    # Generate stress level (1-10 scale)
    stress_level = np.random.normal(5, 2, n_students)
    stress_level = np.clip(stress_level, 1, 10)
    
    # Generate sleep hours per night (4-10 hours)
    sleep_hours = np.random.normal(7, 1.5, n_students)
    sleep_hours = np.clip(sleep_hours, 4, 10)
    
    # Create the target variable (pass/fail) based on a combination of factors
    # Students are more likely to pass if they have:
    # - High study hours, attendance, previous GPA, midterm score, participation
    # - Low stress level, good sleep
    # - Study group participation and extra credit
    
    pass_probability = (
        0.3 * (study_hours / 15) +           # Study hours contribution
        0.2 * (attendance / 100) +           # Attendance contribution
        0.2 * (previous_gpa / 4.0) +         # Previous GPA contribution
        0.15 * (midterm_score / 100) +       # Midterm score contribution
        0.1 * (participation / 100) +        # Participation contribution
        0.05 * study_group +                 # Study group bonus
        0.05 * (extra_credit / 5) +          # Extra credit contribution
        -0.1 * (stress_level / 10) +         # Stress penalty
        0.05 * (sleep_hours / 10)            # Sleep bonus
    )
    
    # Add some noise and convert to binary
    pass_probability += np.random.normal(0, 0.1, n_students)
    pass_probability = np.clip(pass_probability, 0, 1)
    pass_fail = (pass_probability > 0.5).astype(int)
    
    # Create DataFrame
    data = {
        'StudyHours': study_hours,
        'Attendance': attendance,
        'PreviousGPA': previous_gpa,
        'AssignmentsCompleted': assignments_completed,
        'MidtermScore': midterm_score,
        'Participation': participation,
        'StudyGroup': study_group,
        'ExtraCredit': extra_credit,
        'StressLevel': stress_level,
        'SleepHours': sleep_hours,
        'Pass': pass_fail
    }
    
    return pd.DataFrame(data)

# Create the dataset
print("Creating advanced student dataset...")
df = create_student_dataset(500)

# Display basic information about the dataset
print("\n" + "="*60)
print("DATASET OVERVIEW")
print("="*60)
print(f"Dataset shape: {df.shape}")
print(f"Pass rate: {df['Pass'].mean():.2%}")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nDescriptive Statistics:")
print(df.describe())

# Check for missing values
print(f"\nMissing values:\n{df.isnull().sum()}")

# Feature Engineering
print("\n" + "="*60)
print("FEATURE ENGINEERING")
print("="*60)

# Create additional features
df['StudyEfficiency'] = df['StudyHours'] * df['Attendance'] / 100
df['AcademicPerformance'] = (df['PreviousGPA'] + df['MidtermScore']/25) / 2
df['EngagementScore'] = (df['Participation'] + df['AssignmentsCompleted']*10 + df['ExtraCredit']*5) / 3
df['WellnessIndex'] = (df['SleepHours'] - df['StressLevel']) / 2

# Display new features
print("New engineered features:")
print(df[['StudyEfficiency', 'AcademicPerformance', 'EngagementScore', 'WellnessIndex']].head())

# Prepare features and target
feature_columns = [
    'StudyHours', 'Attendance', 'PreviousGPA', 'AssignmentsCompleted',
    'MidtermScore', 'Participation', 'StudyGroup', 'ExtraCredit',
    'StressLevel', 'SleepHours', 'StudyEfficiency', 'AcademicPerformance',
    'EngagementScore', 'WellnessIndex'
]

X = df[feature_columns]
y = df['Pass']

print(f"\nFeature matrix shape: {X.shape}")
print(f"Target distribution: {y.value_counts()}")

# Feature Selection
print("\n" + "="*60)
print("FEATURE SELECTION")
print("="*60)

# Select top 10 features using f_classif
selector = SelectKBest(score_func=f_classif, k=10)
X_selected = selector.fit_transform(X, y)

# Get selected feature names
selected_features = X.columns[selector.get_support()].tolist()
print(f"Selected features: {selected_features}")

# Feature scores
feature_scores = selector.scores_
feature_names = X.columns
feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Score': feature_scores
}).sort_values('Score', ascending=False)

print("\nFeature importance scores:")
print(feature_importance_df)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Advanced Logistic Regression with Hyperparameter Tuning
print("\n" + "="*60)
print("MODEL TRAINING AND OPTIMIZATION")
print("="*60)

# Define parameter grid for hyperparameter tuning
param_grid = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear', 'saga'],
    'max_iter': [1000, 2000, 5000]
}

# Create base model
base_model = LogisticRegression(random_state=42)

# Grid search with cross-validation
print("Performing hyperparameter tuning...")
grid_search = GridSearchCV(
    base_model, param_grid, cv=5, scoring='roc_auc', 
    n_jobs=-1, verbose=1
)

grid_search.fit(X_train_scaled, y_train)

# Get best model
best_model = grid_search.best_estimator_
print(f"\nBest parameters: {grid_search.best_params_}")
print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

# Train the best model
best_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = best_model.predict(X_test_scaled)
y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

# Model Evaluation
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Basic metrics
accuracy = accuracy_score(y_test, y_pred)
auc_score = roc_auc_score(y_test, y_pred_proba)

print(f"Accuracy: {accuracy:.4f}")
print(f"AUC Score: {auc_score:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:")
print(cm)

# Classification Report
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# Cross-validation scores
cv_scores = cross_val_score(best_model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
print(f"\nCross-validation AUC scores: {cv_scores}")
print(f"Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Feature Importance Analysis
print("\n" + "="*60)
print("FEATURE IMPORTANCE ANALYSIS")
print("="*60)

# Get feature coefficients
feature_coef = best_model.coef_[0]
feature_names_selected = [selected_features[i] for i in range(len(selected_features))]

importance_df = pd.DataFrame({
    'Feature': feature_names_selected,
    'Coefficient': feature_coef,
    'Abs_Coefficient': np.abs(feature_coef)
}).sort_values('Abs_Coefficient', ascending=False)

print("Feature coefficients (sorted by absolute value):")
print(importance_df)

# Visualizations
print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

# Set up the plotting style
plt.style.use('default')
fig = plt.figure(figsize=(20, 15))

# 1. Feature Importance Plot
plt.subplot(3, 3, 1)
importance_df.plot(x='Feature', y='Abs_Coefficient', kind='barh', ax=plt.gca())
plt.title('Feature Importance (Absolute Coefficients)')
plt.xlabel('Absolute Coefficient Value')

# 2. Confusion Matrix Heatmap
plt.subplot(3, 3, 2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Fail', 'Pass'], yticklabels=['Fail', 'Pass'])
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')

# 3. ROC Curve
plt.subplot(3, 3, 3)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")

# 4. Precision-Recall Curve
plt.subplot(3, 3, 4)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
avg_precision = average_precision_score(y_test, y_pred_proba)
plt.plot(recall, precision, color='darkorange', lw=2, 
         label=f'PR curve (AP = {avg_precision:.2f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()

# 5. Prediction Probability Distribution
plt.subplot(3, 3, 5)
plt.hist(y_pred_proba[y_test == 0], bins=20, alpha=0.7, label='Fail', color='red')
plt.hist(y_pred_proba[y_test == 1], bins=20, alpha=0.7, label='Pass', color='green')
plt.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.title('Prediction Probability Distribution')
plt.legend()

# 6. Study Hours vs Pass Rate
plt.subplot(3, 3, 6)
study_hours_bins = pd.cut(df['StudyHours'], bins=5)
pass_rate_by_study = df.groupby(study_hours_bins)['Pass'].mean()
study_hours_bins_labels = [f"{interval.left:.1f}-{interval.right:.1f}" for interval in pass_rate_by_study.index]
plt.bar(study_hours_bins_labels, pass_rate_by_study.values)
plt.title('Pass Rate by Study Hours')
plt.xlabel('Study Hours Range')
plt.ylabel('Pass Rate')
plt.xticks(rotation=45)

# 7. Attendance vs Pass Rate
plt.subplot(3, 3, 7)
attendance_bins = pd.cut(df['Attendance'], bins=5)
pass_rate_by_attendance = df.groupby(attendance_bins)['Pass'].mean()
attendance_bins_labels = [f"{interval.left:.1f}-{interval.right:.1f}" for interval in pass_rate_by_attendance.index]
plt.bar(attendance_bins_labels, pass_rate_by_attendance.values)
plt.title('Pass Rate by Attendance')
plt.xlabel('Attendance Range (%)')
plt.ylabel('Pass Rate')
plt.xticks(rotation=45)

# 8. Previous GPA vs Pass Rate
plt.subplot(3, 3, 8)
gpa_bins = pd.cut(df['PreviousGPA'], bins=5)
pass_rate_by_gpa = df.groupby(gpa_bins)['Pass'].mean()
gpa_bins_labels = [f"{interval.left:.1f}-{interval.right:.1f}" for interval in pass_rate_by_gpa.index]
plt.bar(gpa_bins_labels, pass_rate_by_gpa.values)
plt.title('Pass Rate by Previous GPA')
plt.xlabel('Previous GPA Range')
plt.ylabel('Pass Rate')
plt.xticks(rotation=45)

# 9. Correlation Heatmap
plt.subplot(3, 3, 9)
correlation_matrix = df[feature_columns + ['Pass']].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
plt.title('Feature Correlation Matrix')

plt.tight_layout()
plt.show()

# Model Interpretation
print("\n" + "="*60)
print("MODEL INTERPRETATION")
print("="*60)

print("Key insights from the model:")
print(f"1. The model achieved {accuracy:.1%} accuracy on the test set")
print(f"2. AUC score of {auc_score:.3f} indicates {'excellent' if auc_score > 0.9 else 'good' if auc_score > 0.8 else 'fair'} discrimination ability")

print(f"\n3. Most important features for predicting pass/fail:")
for i, row in enumerate(importance_df.head(5).iterrows()):
    feature = row[1]['Feature']
    coef = row[1]['Coefficient']
    direction = "increases" if coef > 0 else "decreases"
    print(f"   {i+1}. {feature}: {direction} pass probability (coef: {coef:.3f})")

print(f"\n4. Model coefficients interpretation:")
print(f"   - Intercept: {best_model.intercept_[0]:.3f}")
print(f"   - The model uses {len(selected_features)} features out of {len(feature_columns)} available")

# Save the model and results
print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Create results summary
results_summary = {
    'Model': 'Advanced Logistic Regression',
    'Accuracy': accuracy,
    'AUC_Score': auc_score,
    'Best_Parameters': grid_search.best_params_,
    'Selected_Features': selected_features,
    'Feature_Importance': importance_df.to_dict('records')
}

# Save to CSV
results_df = pd.DataFrame([results_summary])
results_df.to_csv('model_results.csv', index=False)

# Save feature importance
importance_df.to_csv('feature_importance.csv', index=False)

print("Results saved to:")
print("- model_results.csv")
print("- feature_importance.csv")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print("This advanced logistic regression model provides comprehensive insights")
print("into student performance prediction using multiple features and")
print("sophisticated machine learning techniques.")
