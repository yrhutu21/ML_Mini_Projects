# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 10:34:13 2026

@author: Poornima
"""

#STEP 1:Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Load dataset
df = pd.read_csv("D:\datascience\dataset\quikr_car.csv")
df.info()
#print(dir(pd))
df.head()
df.isnull().sum()
df["name"]
df["name"].str.split() #splitting data for training and testing
df["name"].str.split().str.get(0)
df["name"].str.split().str.slice(0,3)
df["name"]= df["name"].str.split().str.slice(0,3)
df["name"]=df["name"].str.join(" ")
df["company"]
df["Price"]
df["Price"] != "Ask for Price"
df[df["Price"] != "Ask for Price"]
df = df[df["Price"] != "Ask for Price"]
df["Price"].str.replace(",","")
df["Price"]=df["Price"].str.replace(",","")
df = df[df["kms_driven"]!="Petrol"]
df["kms_driven"] = df["kms_driven"].str.replace(",","")
df["kms_driven"].isnull().sum()
df["kms_driven"].fillna(0,inplace=True)
df["kms_driven"]=df["kms_driven"].str.replace("kms","")

#Data Visualisation
x = df["company"].head(10)
y = df["Price"].head(10)
plt.bar(x,y)
plt.xlabel("Company")
plt.ylabel("Price")
plt.title("Company vs Price (Bar Graph)")

#x = df["company"].head(10)
y = df["Price"].head(10)
plt.pie(y)
plt.ylabel("price")
plt.title("Company vs Price (Pie Chart)")

h= df["company"].value_counts()
x = h.keys()
y = h
plt.figure(figsize = (25,10))
plt.bar(x,y)
plt.xticks(rotation =40)
plt.show()
plt.figure(figsize = (12,10))
sns.boxplot(x="company",y="Price",data = df,color = "purple")
plt.xticks(rotation = 40)
plt.show()

