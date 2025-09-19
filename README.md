# Student Pass/Fail Prediction using Logistic Regression

This project demonstrates the use of **Logistic Regression** to predict whether a student will pass or fail based on multiple academic and behavioral factors. The project includes both basic and advanced implementations, showcasing different levels of complexity in machine learning applications.

## Project Overview

### Basic Implementation
- **Simple dataset**: Study hours (1-10 hours) as single feature
- **Target**: Pass (1) or Fail (0)
- **Goal**: Learn fundamental logistic regression concepts

### Advanced Implementation
- **Complex dataset**: 500 students with 14+ features
- **Multiple factors**: Study habits, attendance, performance, wellness
- **Goal**: Professional-level machine learning with comprehensive analysis

## What is Logistic Regression?

Logistic Regression is a statistical method used for binary classification. Unlike linear regression which predicts continuous values, logistic regression predicts the probability of an event occurring (between 0 and 1). It uses the **sigmoid function** to map any real-valued number to a value between 0 and 1.

### Key Concepts:

1. **Sigmoid Function**: `σ(z) = 1 / (1 + e^(-z))`
   - Maps any real number to a probability between 0 and 1
   - S-shaped curve that approaches 0 and 1 asymptotically

2. **Decision Boundary**: 
   - Typically set at 0.5 probability
   - If P(pass) ≥ 0.5 → Predict "Pass"
   - If P(pass) < 0.5 → Predict "Fail"

3. **Cost Function**: Uses log-likelihood (cross-entropy) instead of mean squared error

## Datasets

### Basic Dataset
- **10 data points** with study hours ranging from 1 to 10
- **Binary outcomes**: Students with ≤5 study hours fail, ≥6 study hours pass
- **Simple pattern**: More study hours = higher chance of passing

### Advanced Dataset (500 students)
- **Study Hours**: 1-15 hours per week
- **Attendance**: 60-100% class attendance
- **Previous GPA**: 1.0-4.0 from previous semester
- **Assignments Completed**: 0-10 assignments
- **Midterm Score**: 0-100 points
- **Participation Score**: 0-100 points
- **Study Group**: Binary (participates or not)
- **Extra Credit**: 0-5 extra credit attempts
- **Stress Level**: 1-10 scale
- **Sleep Hours**: 4-10 hours per night
- **Engineered Features**: Study efficiency, academic performance, engagement score, wellness index

## Project Structure

```
├── logistic_regression.py           # Basic implementation
├── advanced_logistic_regression.py  # Advanced implementation
├── requirements.txt                 # Dependencies
├── README.md                       # This file
├── model_results.csv               # Advanced model results (generated)
└── feature_importance.csv          # Feature importance analysis (generated)
```

## Dependencies

Install the required packages using:
```bash
pip install -r requirements.txt
```

Required libraries:
- `numpy`: Numerical computing
- `pandas`: Data manipulation
- `scikit-learn`: Machine learning algorithms
- `matplotlib`: Data visualization
- `seaborn`: Statistical data visualization

## How to Run

### Basic Implementation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the basic script:
   ```bash
   python logistic_regression.py
   ```

### Advanced Implementation
1. Install dependencies (same as above)

2. Run the advanced script:
   ```bash
   python advanced_logistic_regression.py
   ```

3. View generated results:
   - `model_results.csv`: Model performance metrics
   - `feature_importance.csv`: Feature importance analysis

## Code Explanation

### Basic Implementation

#### 1. Data Preparation
```python
# Simple dataset
data = {
    'StudyHours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Pass': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
}
```

#### 2. Model Training & Evaluation
- **Train-Test Split**: 80% training, 20% testing
- **Simple Model**: Basic LogisticRegression()
- **Basic Metrics**: Accuracy, confusion matrix, classification report
- **Visualization**: Scatter plot with sigmoid curve

### Advanced Implementation

#### 1. Complex Dataset Generation
- **500 students** with realistic feature distributions
- **14 features** including academic and behavioral factors
- **Feature Engineering**: Creates meaningful derived features

#### 2. Advanced Preprocessing
- **Feature Selection**: SelectKBest with f_classif (top 10 features)
- **Feature Scaling**: StandardScaler for normalization
- **Data Validation**: Missing value checks and data quality assessment

#### 3. Hyperparameter Optimization
- **GridSearchCV**: Tests multiple parameter combinations
- **Cross-Validation**: 5-fold CV for robust evaluation
- **Multiple Solvers**: liblinear, saga with different penalties

#### 4. Comprehensive Evaluation
- **Multiple Metrics**: Accuracy, AUC, Precision, Recall, F1-Score
- **ROC Curve**: True Positive Rate vs False Positive Rate
- **Precision-Recall Curve**: Precision vs Recall at different thresholds
- **Confusion Matrix**: Detailed classification breakdown

#### 5. Advanced Visualizations (9 plots)
- Feature importance analysis
- Confusion matrix heatmap
- ROC and Precision-Recall curves
- Prediction probability distributions
- Pass rate analysis by different features
- Feature correlation heatmap

#### 6. Model Interpretation
- **Feature Importance**: Coefficient analysis and ranking
- **Model Insights**: Key factors affecting student success
- **Performance Analysis**: Detailed model evaluation
- **Results Export**: CSV files with comprehensive results

## Expected Output

### Basic Implementation
The basic script will display:
1. **Dataset preview**: First few rows of data
2. **Training/testing split**: Data shapes
3. **Model parameters**: Intercept and coefficient
4. **Predictions**: Predicted vs actual outcomes
5. **Performance metrics**: Accuracy, confusion matrix, classification report
6. **Visualization**: Plot showing data points and logistic curve

### Advanced Implementation
The advanced script will display:
1. **Dataset overview**: Shape, pass rate, descriptive statistics
2. **Feature engineering**: New derived features
3. **Feature selection**: Top 10 most important features
4. **Hyperparameter tuning**: Best parameters and CV scores
5. **Model evaluation**: Comprehensive metrics and analysis
6. **Feature importance**: Coefficient analysis and ranking
7. **9 visualizations**: Multiple plots for comprehensive analysis
8. **Model interpretation**: Key insights and performance summary
9. **Generated files**: CSV files with detailed results

## Key Insights

### Basic Implementation
1. **Study Hours Impact**: The model learns that more study hours increase the probability of passing
2. **Decision Boundary**: Around 5.5 study hours, the probability crosses the 0.5 threshold
3. **Model Performance**: High accuracy due to the clear pattern in the data

### Advanced Implementation
1. **Multi-Factor Analysis**: Identifies which features most strongly predict student success
2. **Feature Interactions**: Shows how different factors work together
3. **Model Performance**: Comprehensive evaluation across multiple metrics
4. **Feature Importance**: Ranks features by their predictive power
5. **Realistic Patterns**: More complex decision boundaries reflecting real-world scenarios
6. **Professional Insights**: Detailed analysis suitable for educational institutions

## Real-World Applications

This simple example demonstrates concepts used in:
- **Educational Analytics**: Predicting student success
- **Medical Diagnosis**: Disease prediction based on symptoms
- **Marketing**: Customer churn prediction
- **Finance**: Credit approval decisions

## Extensions

### For Basic Implementation
- **Multiple features**: Add attendance, previous grades, test scores
- **Larger dataset**: Use real student performance data
- **Feature engineering**: Create derived features
- **Cross-validation**: More robust model evaluation
- **Hyperparameter tuning**: Optimize model parameters

### For Advanced Implementation
- **Real data**: Replace synthetic data with actual student records
- **More features**: Add demographic, socioeconomic, and environmental factors
- **Ensemble methods**: Combine multiple models for better performance
- **Deep learning**: Try neural networks for complex pattern recognition
- **Time series**: Analyze performance trends over time
- **Deployment**: Create web application for real-time predictions

## Understanding the Math

The logistic regression model learns:
- **Intercept (β₀)**: Baseline log-odds
- **Coefficient (β₁)**: How study hours affect log-odds

The probability of passing is calculated as:
```
P(Pass) = 1 / (1 + e^(-(β₀ + β₁ × StudyHours)))
```

## Learning Path

### Beginner Level
1. Start with `logistic_regression.py` to understand basic concepts
2. Focus on the mathematical foundation and simple visualization
3. Experiment with different study hour values

### Intermediate Level
1. Move to `advanced_logistic_regression.py` for comprehensive analysis
2. Study feature engineering and selection techniques
3. Understand hyperparameter tuning and cross-validation

### Advanced Level
1. Modify the advanced implementation with your own features
2. Try different machine learning algorithms
3. Implement the extensions mentioned above

This project provides a complete learning journey from basic concepts to professional-level machine learning implementation!
