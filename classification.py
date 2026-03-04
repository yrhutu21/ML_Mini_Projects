# -*- coding: utf-8 -*-
"""
Created on Tue Feb  3 09:22:32 2026

@author: Poornima
"""
#STEP 1:Import lib
import pandas as pd #manipulating data
import numpy as np #mathematical calculation

#STEP 2:Load Dataset
df = pd.read_csv("D:\datascience\dataset\loan_data.csv")
#df = pd.read_csv("D:\datascience\dataset\loan_data mod.csv")
df.head()

#STEP 3:Features and Target seperation
x = df[['age','income','credit_score','loan_amount']]
y = df['approval_status']

#STEP 4:Train-Test Split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2 , random_state=42)

#STEP 5:Logistic Regression
from sklearn.linear_model import LogisticRegression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(x_train,y_train)

#STEP 6:Prediction & Evaluation
#logistic regression
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score
y_pred_log = log_model.predict(x_test)
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred_log))
print("Classification Report:\n",classification_report(y_test,y_pred_log))
print("Accuracy:\n",accuracy_score(y_test,y_pred_log))

#STEP 7:Feature Scaling
#knn
from sklearn.preprocessing import StandardScaler #normalisation
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#STEP 8:Train KNN with different K values
k=3
from sklearn.neighbors import KNeighborsClassifier
knn3 = KNeighborsClassifier(n_neighbors=3)
knn3.fit(x_train_scaled,y_train)
y_pred_knn3 = knn3.predict(x_test_scaled)
print("K=3 Accuracy:", accuracy_score(y_test,y_pred_knn3))

k=5
knn5 = KNeighborsClassifier(n_neighbors=5)
knn5.fit(x_train_scaled,y_train)
y_pred_knn5 = knn5.predict(x_test_scaled)
print("K=5 Accuracy:", accuracy_score(y_test,y_pred_knn5))

k=7
knn7 = KNeighborsClassifier(n_neighbors=7)
knn7.fit(x_train_scaled,y_train)
y_pred_knn7 = knn7.predict(x_test_scaled)
print("K=7 Accuracy:", accuracy_score(y_test,y_pred_knn7))

#STEP 9:Train Decision Tree Model
#decision tree
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier(random_state = 42)  
dt_model.fit(x_train,y_train)

#STEP 10:Prediction & Evaluation
y_pred_dt = dt_model.predict(x_test)
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred_dt))
print("Classification Report:\n",classification_report(y_test,y_pred_dt))
print("Accuracy:\n",accuracy_score(y_test,y_pred_dt))

#STEP 11:Model Comparison Summary
results = pd.DataFrame({
    'Model':['Logistic Regression', 'KNN (Best K)','Decision Tree'],
    'Accuracy': [
        accuracy_score(y_test, y_pred_log),
        max(
            accuracy_score(y_test, y_pred_knn3),
            accuracy_score(y_test, y_pred_knn5),
            accuracy_score(y_test, y_pred_knn7)
        ),
       accuracy_score(y_test, y_pred_dt)
        ]   
    })
print(results)  

#STEP 12:Save Predictions
#df_test = x_test.copy()
#df_test['Actual'] = y_test
#df_test['Predicted'] = y_pred_dt
#df_test.to_csv("loan_predictions.csv",index = False) 

#Data Visualisation 
#Logistic Regression
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
cm_log = confusion_matrix(y_test, y_pred_log)
plt.figure()
plt.imshow(cm_log)
plt.title("Confusion Matrix - Logisiic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks([0,1])
plt.yticks([0.1])

for i in range(2):
    for j in range(2):
        plt.text(j,i,cm_log[i,j],ha = "center",va = "center")
plt.show()
        