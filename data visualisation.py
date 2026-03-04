# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 08:57:35 2026

@author: Poornima
"""

#STEP 1:Import libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#STEP 2:Load the dataset
df = pd.read_csv("D:\datascience\dataset\housing_prices.csv")

#STEP 3:Basic data inspection
df.head() #top file
df.tail() #bottom file
df.shape #size of dataset
df.columns #no of columns
df.info() #complete information of data

#STEP 4:Statistical Summary
df.describe()

#STEP 5:Check missing values
df.isnull() .sum()

#STEP 6:Univariate Analysis
#Histogram(Distribution)
plt.figure()
plt.hist(df['Price_Lakhs'], bins = 60)
plt.title("Price distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

#STEP 7:Bivariate Analysis
#Scatter Plot(Area vs Price)
plt.figure()
plt.scatter(df['Area_sqft'],df['Price_Lakhs'])
plt.title("Area vs Price")
plt.xlabel("Area")
plt.ylabel("Price")
plt.show

#Bar Plot(Location vs Avg Price)
df.groupby('Location')['Price_Lakhs'].mean().plot(kind='bar')
plt.title("Average Price by Location")
plt.xlabel("Location")
plt.ylabel("Average Price")
plt.show

#Bar Plot(Bedrooms vs Price)
df.groupby('Bedrooms')['Price_Lakhs'].mean().plot(kind='bar')
plt.title("Average Price by Number of Bedrooms")
plt.xlabel("Bedrooms")
plt.ylabel("Average Price")
plt.show

#Bar Plot(Area vs Price)
df.groupby('Area_sqft')['Price_Lakhs'].mean().plot(kind='bar')
plt.title("Average Price by Area")
plt.xlabel("Area")
plt.ylabel("Average Price")
plt.show

#STEP 8:Multivariate Analysis
#Most imp:Area
#Moderate imp:Bedrooms,Bathrooms
#High imp:Location
#Correlation Matrix
corr = df.corr(numeric_only = True)

#Heatmap
plt.figure(figsize = (6,4))
sns.heatmap(corr,annot = True)
plt.title("Correlation heatmap")
plt.show()

#STEP 9:Save data for modeling
df.to_csv("dataset/housing_eda_ready.csv",index = False)

