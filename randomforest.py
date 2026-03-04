# -*- coding: utf-8 -*-
"""
Created on Thu Feb  5 09:16:43 2026

@author: Poornima
"""
#STEP 1:Import libraries
import pandas as pd
import numpy as np
import seaborn as sns

#STEP 2:load dataset
df = pd.read_csv("D:\datascience\dataset\loan_data.csv")

#STEP 3:Features & Target
x = df[['age','income','credit_score','loan_amount']]
y = df['approval_status']

#STEP 4:Train-Test-Split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2, random_state=42)

#Model 1:Random Forest
#STEP 5:Train Random forest Model
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
    )
rf_model.fit(x_train,y_train)

#STEP 6:Prediction & Evaluation
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
y_pred_rf = rf_model.predict(x_test)
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred_rf))
print("Classification Report:\n",classification_report(y_test,y_pred_rf))
print("Accuracy:\n", accuracy_score(y_test,y_pred_rf))

#STEP 7:Feature Importance
importance = pd.DataFrame({
    'Feature':x.columns,
    'Importance':rf_model.feature_importances_
    }).sort_values(by = 'Importance',ascending = False)

#Model 2:support Vector Machine(SVM)
#STEP 8:Feature Scaling
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#STEP 9:Train SVM Model
from sklearn.svm import SVC
svm_model = SVC(kernel = 'rbf')
svm_model.fit(x_train_scaled, y_train)

#STEP 10:Prediction & Evaluation
y_pred_svm = svm_model.predict(x_test_scaled)
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred_svm))
print("Classification Report:\n",classification_report(y_test,y_pred_svm))
print("Accuracy:\n", accuracy_score(y_test,y_pred_svm))

#STEP 11:Model Comparison
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf)) 
print("SVM Accurcy:",accuracy_score(y_test,y_pred_svm))