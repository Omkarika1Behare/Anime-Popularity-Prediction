from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import pandas as pd
import joblib

df_anime=pd.read_csv("anime_cleaned.csv")

#Select Features
X=df_anime[["Score","Episodes","Favorites"]]
y=df_anime["Popularity"]

#Split Dataset
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#Train Linear Regression
linear_model_v2=LinearRegression()
linear_model_v2.fit(X_train,y_train)
joblib.dump(linear_model_v2,"linear_model_v2.pkl")

#Train Decision Tree Model
tree_model_v2=DecisionTreeRegressor(random_state=42)
tree_model_v2.fit(X_train,y_train)
joblib.dump(tree_model_v2,"tree_model_v2.pkl")

#Train Random Forest
forest_model_v2=RandomForestRegressor(n_estimators=100,random_state=42)
forest_model_v2.fit(X_train,y_train)
joblib.dump(forest_model_v2,"forest_model_v2.pkl")


print(pd.DataFrame({
    "Feature":X.columns,
    "Importance":forest_model_v2.feature_importances_
}))

#Predictions
linear_pred=linear_model_v2.predict(X_test)
tree_pred=tree_model_v2.predict(X_test)
forest_pred=forest_model_v2.predict(X_test)

#Compare Models
print("Linear Regression R2:",r2_score(y_test,linear_pred))
print("Decision Tree R2:",r2_score(y_test,tree_pred))
print("Random Forest R2:",r2_score(y_test,forest_pred))