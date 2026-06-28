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

#Clean Dataset
print(df_anime.shape)
df_anime.to_csv("anime_cleaned.csv",index=False)
print("Clean Dataseet saved successfully")