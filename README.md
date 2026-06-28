# Anime Popularity Prediction

## Project Overview

This project predicts the popularity rank of an anime using Machine Learning. The prediction is based on features such as anime score, number of episodes, favorites, and members. Multiple machine learning algorithms are trained and compared to determine the best-performing model.

A Streamlit web application is also developed to allow users to enter anime details and receive a predicted popularity rank.

---

## Objectives

- Perform data cleaning and preprocessing.
- Analyze anime dataset using Exploratory Data Analysis (EDA).
- Train multiple Machine Learning models.
- Compare model performance using R² Score.
- Visualize feature importance.
- Deploy the model using Streamlit.
- Save trained models using Joblib.

---

## Dataset

Dataset used:

- anime.csv
- ratings.csv

The cleaned dataset generated during preprocessing:

- anime_cleaned.csv

---

## Features Used

### Version 1
- Score
- Episodes
- Members

### Version 2
- Score
- Episodes
- Favorites

Target Variable:

- Popularity Rank

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

---

## Machine Learning Models

The following models were trained and compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

---

## Project Files

```
Anime_Popularity_Prediction/

├── anime.csv
├── anime_cleaned.csv
├── ratings.csv
├── main.py
├── model.py
├── model_v2.py
├── app.py
├── app_v2.py
├── linear_model.pkl
├── tree_model.pkl
├── forest_model.pkl
├── linear_model_v2.pkl
├── tree_model_v2.pkl
├── forest_model_v2.pkl
```

---

## Project Workflow

1. Load dataset
2. Clean missing values
3. Convert required columns into numeric format
4. Perform Exploratory Data Analysis
5. Visualize important features
6. Train Machine Learning models
7. Compare model performance
8. Save trained models using Joblib
9. Build Streamlit web application
10. Predict anime popularity rank

---

## Feature Importance

The project compares how different features influence the popularity prediction.

Example features:

- Score
- Episodes
- Favorites
- Members

Random Forest feature importance is visualized using a bar chart.

---

## Model Evaluation

Evaluation Metric:

- R² Score

Example comparison:

| Model | R² Score |
|--------|----------|
| Linear Regression | 0.46 |
| Decision Tree | 0.76 |
| Random Forest | 0.82 |

Random Forest performed the best.

---

## Streamlit Application

The web application allows users to:

- Select a Machine Learning model
- Enter Anime Score
- Enter Number of Episodes
- Enter Favorites (or Members in Version 1)
- Predict Popularity Rank
- Compare predictions from all models
- View model accuracy
- View feature importance graph

---

## Future Improvements

- Anime Recommendation System
- Hyperparameter Tuning
- Cross Validation
- XGBoost Regression
- LightGBM
- Deployment on Streamlit Cloud
- Better Feature Engineering

---

## Learning Outcomes

This project helped in understanding:

- Data Cleaning
- Data Visualization
- Feature Engineering
- Regression Algorithms
- Model Evaluation
- Model Saving using Joblib
- Streamlit Deployment
- End-to-End Machine Learning Workflow

---

## Author

Developed by **Omkarika Lalit Behare**

Bachelor of Engineering (Electronics and Telecommunication)

Machine Learning & Data Science Enthusiast