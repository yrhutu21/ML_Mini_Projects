# -*- coding: utf-8 -*-
"""
Created on Fri Feb  6 11:26:14 2026

@author: Poornima
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

#Sample data
data = {
"customer":["Riya","Aman","Faizan","Neha","Imran","Sneha"],
"age":[20,30,42,22,38,25],
"expending":[100,200,300,110,290,130]        
 }
df = pd.DataFrame(data)
x = df[["age","expending"]]
Model = KMeans(n_clusters = 2,random_state = 42,n_init=10)

df["group"] = Model.fit_predict(x)
plt.figure(figsize=(6,5))

for group in df["group"].unique():
    group_data = df[df["group"]==group]
    
plt.scatter(group_data["age"],group_data["expending"],label = f"group{group}")
plt.xlabel("age")
plt.ylabel("Expenditure")
plt.title("Customer Segments (K-Means)")
plt.legend()
plt.grid(True)
plt.show()
print(df)