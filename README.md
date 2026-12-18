# Customer Churn Prediction

This is my first end-to-end Machine Learning project. I built this project to understand how Machine Learning works in a real-world problem and how to use a trained model in a web application.

The project predicts whether a telecom customer is likely to leave the service or continue using it.

## About the Project

Customer churn means when a customer stops using a company's service.

In this project, I used customer details such as their contract, internet services, monthly charges, tenure, and payment method to predict whether they are likely to churn.

I also created a simple web application using Streamlit where users can enter customer details and get a prediction.

## Dataset

I used the IBM Telco Customer Churn dataset.

- Total records: 7,043
- Total columns: 21
- Target column: Churn
- Prediction classes: Yes (Churn) and No (Stay)

## Tools and Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## What I Learned and Implemented

While building this project, I worked on:

- Loading and understanding a dataset.
- Checking and handling missing values.
- Performing basic Exploratory Data Analysis (EDA).
- Understanding numerical and categorical features.
- Splitting data into training and testing sets.
- Applying StandardScaler for numerical features.
- Using OneHotEncoder for categorical features.
- Training different Machine Learning models.
- Evaluating models using accuracy, precision, recall, and F1-score.
- Saving and loading a trained model using Joblib.
- Connecting the model with a Streamlit application.

## Models I Tried

I trained and compared five Machine Learning models:

1. Logistic Regression
2. Balanced Logistic Regression
3. Decision Tree
4. Random Forest
5. Support Vector Machine (SVM)

## Model Comparison

These are the results I got on my test dataset:

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% |
| Balanced Logistic Regression | 73.81% | 50.43% | 78.34% | 61.36% |
| Decision Tree | 74.31% | 51.68% | 49.47% | 50.55% |
| Random Forest | 77.00% | 55.90% | 63.37% | 59.40% |
| SVM | 74.38% | 51.15% | 77.27% | 61.55% |

I selected Balanced Logistic Regression as my final model because it achieved the highest recall for identifying customers who are likely to churn.

## My Streamlit Application

I created a simple interface where users can:

- Enter customer information.
- Select different services and contract details.
- Enter monthly and total charges.
- Get a churn or stay prediction.
- View estimated churn and stay probabilities.

## Project Structure

```text
Customer-Churn-Prediction/
│
├── dataset/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model.pkl
│   └── preprocessor.pkl
│
├── src/
│   └── data_exploration.py
│
├── app.py
├── test_predictions.py
└── README.md
```

## How to Run This Project

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_URL
```

**2. Open the project folder**

```bash
cd Customer-Churn-Prediction
```

**3. Install the required libraries**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

## What I Want to Improve Next

This is my first project, so there are still many things I want to learn and improve.

Some things I would like to work on in the future:

- Learning more about Streamlit.
- Improving the application interface.
- Trying hyperparameter tuning.
- Understanding probability and decision thresholds better.
- Exploring more Machine Learning algorithms.

---

**This project is part of my journey of learning Machine Learning through practical implementation.**

## Screenshots

### Customer Information Form

![Input Interface](screenshots/input_interface.png)

### Prediction Result

![Prediction Result](screenshots/prediction_result.png)