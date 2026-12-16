🏠 House Price Prediction with Linear Regression

Welcome to part of my Machine Learning Engineering Journey! In this project, I built a House Price Prediction model from scratch in Python using scikit-learn, combining hands-on implementation with a deep dive into the underlying mathematics—from cost functions and partial derivatives to gradient descent and evaluation metrics.

📌 Project Overview

The goal of this project is to predict continuous house prices based on property features using Linear Regression. Rather than treating the algorithm as a black box, this repository documents both the code implementation and the mathematical intuition behind how the model learns.

🧠 Mathematical Foundations Covered

### 1. The Prediction Equation

$$
\hat{y} = w_1x_1 + w_2x_2 + \dots + w_nx_n + b
$$

- **$\hat{y}$**: Predicted house price
- **$x_i$**: Input features (e.g., area, bedrooms, location metrics)
- **$w_i$**: Weights (slopes) representing how much the price changes per unit increase in each feature
- **$b$**: Bias (intercept) representing the baseline prediction

### 2. Cost Function (Mean Squared Error)

$$
J(w, b) = \frac{1}{2n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2
$$

### 3. Optimization via Gradient Descent

$$
\frac{\partial J}{\partial w} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)x_i \qquad \frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)
$$

$$
w := w - \alpha \frac{\partial J}{\partial w} \qquad b := b - \alpha \frac{\partial J}{\partial b}
$$

📊 Model Evaluation Results

After training the model and running predictions on the unseen test split (X_test), the model achieved the following performance:

Metric Score What It Signifies
MAE (Mean Absolute Error)
32,691.58 On average, predicted house prices differ from actual prices by ~32,692 units.
MSE (Mean Squared Error)
2,431,796,830.38 Average of squared errors; heavily penalizes large misses during training.
RMSE (Root Mean Squared Error)
49,313.25 Since RMSE is ~1.5x larger than MAE, a few high-variance outlier homes are pulling error upward.

🛠️ Tech Stack

• Language: Python 3
• Data Manipulation: pandas, numpy
• Machine Learning: scikit-learn (LinearRegression, train_test_split, metrics)

🚀 How to Run Locally

1. Clone the repository:bash
   git clone https://github.com/https://github.com/rwtsandeepsingh/ml-learning-journey.git
   cd <ml-learning-journey.git>
   Use code with caution.
2. Install dependencies:bash
   pip install numpy pandas scikit-learn
   Use code with caution.
3. Run the notebook or script:bash
   python house_price_predictor.py
   Use code with caution.
   (Or open the .ipynb file in Jupyter Notebook / VS Code.)

💡 Key Takeaways & Lessons Learned

• Input Shapes Matter: scikit-learn expects 2D feature containers (X_test) rather than 1D Series objects when calling .predict().
• Interpreting Error in Context: An RMSE of ~49.3k means very different things depending on whether average home prices are 300k or 5M—comparing error metrics against the target mean and R² score is essential.
• Outlier Sensitivity: Comparing MAE against RMSE immediately highlights whether large outlier errors are disproportionately affecting predictions.

🔮 Future Improvements

• Add Feature Scaling (StandardScaler) and check feature correlations.
• Compare baseline Linear Regression against Ridge / Lasso Regularization and Decision Tree / Random Forest Regressors to reduce outlier error.
• Plot Residual Diagnostics to inspect error distribution across price ranges.
Follow along with my ML engineering journey on LinkedIn!
