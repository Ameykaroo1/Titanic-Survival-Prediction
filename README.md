# Titanic Survival Prediction

## Overview

This project predicts passenger survival on the Titanic using machine learning techniques and passenger demographic information. The objective is to build an accurate classification model while demonstrating effective feature engineering, missing value handling, model training, and explainability.

The project uses the Titanic Survival Dataset and focuses on extracting meaningful features such as passenger titles, family size, and cabin availability to improve prediction performance.

---

## Dataset

**Source:** Kaggle Titanic Survival Dataset

The dataset contains information about Titanic passengers, including:

* PassengerId
* Survived (Target Variable)
* Pclass
* Name
* Sex
* Age
* SibSp
* Parch
* Ticket
* Fare
* Cabin
* Embarked

### Target Variable

* **Survived = 1** → Passenger survived
* **Survived = 0** → Passenger did not survive

---

## Project Objectives

* Perform data preprocessing and cleaning
* Handle missing values effectively
* Create new features through feature engineering
* Encode categorical variables
* Train and evaluate classification models
* Explain model predictions using feature importance
* Save the trained model for future inference

---

## Feature Engineering

Several new features were created to improve model performance:

### 1. Passenger Title

Extracted titles from passenger names.

Examples:

* Mr
* Mrs
* Miss
* Master
* Dr

This feature helps capture social status and demographic information.

### 2. Family Size

Calculated using:

FamilySize = SibSp + Parch + 1

This feature represents the total number of family members traveling together.

### 3. Cabin Presence

Created a binary feature indicating whether cabin information exists.

* 1 = Cabin information available
* 0 = Cabin information missing

---

## Data Preprocessing

### Missing Value Handling

| Column   | Strategy                |
| -------- | ----------------------- |
| Age      | Filled with Median      |
| Cabin    | Replaced with "Unknown" |
| Embarked | Filled with Mode        |

### Categorical Encoding

The following columns were encoded into numerical values:

* Sex
* Embarked
* Title

### Removed Columns

The following columns were removed because they provide limited predictive value or contain high-cardinality text:

* PassengerId
* Name
* Ticket
* Cabin

---

## Machine Learning Model

### Random Forest Classifier

Random Forest was selected because:

* Handles mixed feature types well
* Robust to overfitting
* Provides feature importance scores
* Performs strongly on tabular datasets

Model Parameters:

* n_estimators = 200
* random_state = 42

---

## Model Evaluation

The model was evaluated using:

* Accuracy Score
* Precision
* Recall
* F1-Score
* Classification Report

Example:

Accuracy: 85% - 90% (may vary depending on preprocessing and train-test split)

---

## Model Explainability

Feature importance was used to understand which features contribute most to survival prediction.

Important features typically include:

1. Sex
2. Pclass
3. Fare
4. Age
5. Title
6. FamilySize

This helps explain how the model makes decisions and increases interpretability.

---

## Project Structure

```text
Titanic-Survival-Prediction/
│
├── titanic.csv
├── Titanic_Survival_Prediction.ipynb
├── titanic_model.pkl
├── README.md
│
└── outputs/
    ├── feature_importance.png
    └── evaluation_results.txt
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd Titanic-Survival-Prediction
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

---

## Running the Project

Open the notebook:

```bash
jupyter notebook
```

Run all cells sequentially to:

1. Load data
2. Preprocess data
3. Engineer features
4. Train model
5. Evaluate performance
6. Save model

---

## Inference Example

```python
import joblib

model = joblib.load("titanic_model.pkl")

sample = [[1,1,25,0,0,50,2,3,1,0]]

prediction = model.predict(sample)

print("Survived" if prediction[0] == 1 else "Not Survived")
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Joblib
* Jupyter Notebook

---

## Results

The model successfully predicts Titanic passenger survival based on demographic and travel information. Feature engineering significantly improves model performance by incorporating social status, family relationships, and cabin information.

---

## Future Improvements

* Hyperparameter tuning using GridSearchCV
* XGBoost and LightGBM implementation
* SHAP explainability visualizations
* Streamlit deployment for real-time predictions
* Model comparison dashboard

---

## Author

**Amey Karoo**

B.Tech Computer Science Student

Machine Learning | Data Science | Web Development
