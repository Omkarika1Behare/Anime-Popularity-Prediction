import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#Load Files
df_anime=pd.read_csv("anime.csv")

#Cleaning Score Column
df_anime["Score"]=df_anime["Score"].replace("UNKNOWN",pd.NA)
df_anime["Score"]=pd.to_numeric(df_anime["Score"])
df_anime=df_anime.dropna(subset=["Score"])

#Cleaning Episode Column
df_anime["Episodes"]=df_anime["Episodes"].replace("UNKNOWN",pd.NA)
df_anime["Episodes"]=pd.to_numeric(df_anime["Episodes"])
df_anime=df_anime.dropna(subset=["Episodes"])

#Creating Clean Dataset
print(df_anime.shape)
df_anime.to_csv("anime_cleaned.csv",index=False)
print("Clean Dataseet saved successfully")

#Top 10 Most Popular Anime Graph
top10=df_anime.sort_values(by="Popularity").head(10)
plt.figure(figsize=(10,6))
plt.barh(top10["Name"],top10["Popularity"])
plt.title("Top 10 Most Popular Anime")
plt.xlabel("Popularity Rank")
plt.ylabel("anime")
plt.gca().invert_yaxis()
plt.show()

#Top Rated Anime Graph
top_score=df_anime.sort_values(by="Score",ascending=False).head(10)
plt.figure(figsize=(10,6))
plt.barh(top_score["Name"],top_score["Score"])
plt.tight_layout()
plt.title("Top 10 Highest Rated Anime")
plt.xlabel("Score")
plt.ylabel("Anime")
plt.gca().invert_yaxis()
plt.show()

#Score Distribution
plt.figure(figsize=(8,5))
plt.hist(df_anime["Score"],bins=20)
plt.title("Anime Score Distribution")
plt.xlabel("Score")
plt.ylabel("Count")
plt.show()

#Episode Distribution
plt.figure(figsize=(8,5))
plt.hist(df_anime["Episodes"],bins=50)
plt.xlim(0,300)  #Focuses on majority of Anime
plt.title("Episode Distribution")
plt.xlabel("Episodes")
plt.ylabel("Count")
plt.show()

#Members VS score
plt.figure(figsize=(8,6))
plt.scatter(df_anime["Members"],df_anime["Score"])
plt.title("Members VS Score")
plt.xlabel("Members")
plt.ylabel("Score")
plt.show()

#Correlation Heatmap
numeric_df=df_anime.select_dtypes(include=["int64","float64"])
plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(),annot=True,cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
