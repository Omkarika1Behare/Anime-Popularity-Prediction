from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import pandas as pd
import joblib

df_anime=pd.read_csv("anime_cleaned.csv")

#Select Features
X=df_anime[["Score","Episodes","Members","Favorites"]]
y=df_anime["Popularity"]

#Split Dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#Train Linear Regression
linear_model=LinearRegression()
linear_model.fit(X_train,y_train)
joblib.dump(linear_model,"linear_model.pkl")

#Train Decision Tree Model
tree_model=DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train,y_train)
joblib.dump(tree_model,"tree_model.pkl")

#Train Random Forest
forest_model=RandomForestRegressor(n_estimators=100,random_state=42)
forest_model.fit(X_train,y_train)
joblib.dump(forest_model,"forest_model.pkl")

print(pd.DataFrame({
    "Feature":X.columns,
    "Importance":forest_model.feature_importances_
}))

#Predictions
linear_pred=linear_model.predict(X_test)
tree_pred=tree_model.predict(X_test)
forest_pred=forest_model.predict(X_test)

#Compare Models
print("Linear Regression R2:",r2_score(y_test,linear_pred))
print("Decision Tree R2:",r2_score(y_test,tree_pred))
print("Random Forest R2:",r2_score(y_test,forest_pred))