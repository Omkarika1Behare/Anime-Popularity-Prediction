import pandas as pd
import joblib
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

df_anime=pd.read_csv("anime_cleaned.csv")

#Select Features
X=df_anime[["Score","Episodes","Members","Favorites"]]
y=df_anime["Popularity"]

#Split Dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#Train Linear Regression
linear_model=joblib.load("linear_model.pkl")

#Train Decision Tree Model
tree_model=joblib.load("tree_model.pkl")

#Train Random Forest
forest_model=joblib.load("forest_model.pkl")

#Title
st.title("Anime Popularity Prediction")

#User selects model
model_choice=st.selectbox(
    "Choose Model",
    [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ]
)

#User Inputs
score=st.number_input(
    "Anime Score",
    min_value=0.0,
    max_value=10.0,
    value=8.0
)

episodes=st.number_input(
    "Episodes",
    min_value=1,
    value=12
)

members=st.number_input(
    "Members",
    min_value=1,
    value=100000
)

favorites=st.number_input(
    "Favorites",
    min_value=0,
    value=10000
)

#Create input Dataframe
future_data=pd.DataFrame({
    "Score":[score],
    "Episodes":[episodes],
    "Members":[members],
    "Favorites":[favorites]
})

#Predict
if model_choice=="Linear Regression":prediction=linear_model.predict(future_data)
elif model_choice=="Decision Tree":prediction=tree_model.predict(future_data)
else:prediction=forest_model.predict(future_data)

#Display Prediction
st.subheader("Predicted Popularity Rank")
st.success(int(prediction[0]))

#Show Predictions from all models
linear_prediction=linear_model.predict(future_data)
tree_prediction=tree_model.predict(future_data)
forest_prediction=forest_model.predict(future_data)
comparison=pd.DataFrame({
    "Model":[
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Predicted Popularity":[
        int(linear_prediction[0]),
        int(tree_prediction[0]),
        int(forest_prediction[0])
    ]
})

st.subheader("Model Comparison")
st.dataframe(comparison)

#Display Model Accuracy
linear_r2=r2_score(
    y_test,
    linear_model.predict(X_test)
)

tree_r2=r2_score(
    y_test,
    tree_model.predict(X_test)
)

forest_r2=r2_score(
    y_test,
    forest_model.predict(X_test)
)

accuracy=pd.DataFrame({
    "Model":[
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "R2 Score":[
        linear_r2,tree_r2,forest_r2
    ]
})

st.subheader("Model Accuracy")
st.dataframe(accuracy)

#Display Best Model
best_model=accuracy.loc[
    accuracy["R2 Score"].idxmax(),"Model"
]

st.success(f"Best Model: {best_model}")

#Feature Importances
st.subheader("Feature Importance")

feature_df=pd.DataFrame({
    "Feature":X.columns,
    "Importance":forest_model.feature_importances_
})

feature_df=feature_df.sort_values(
    by="Importance",
    ascending=False
)

st.bar_chart(feature_df.set_index("Feature"))