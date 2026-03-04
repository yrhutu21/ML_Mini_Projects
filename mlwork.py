#step 1: import librarires
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#step 2: load dataset
df=pd.read_csv("D:\datascience\dataset\housing_eda_ready.csv")

#step 3: select featurenand target
x=df[['Area_sqft']]
y=df[['Price_Lakhs']]

#step 4: Train test split
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

 # step 5: build simple linear regression model
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(x_train,y_train)

#step 6: predictions
y_pred=model.predict(x_test)

#step 7: model evaluation
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
mae=mean_absolute_error(y_test, y_pred)
mse=mean_squared_error(y_test, y_pred)
rmse=np.sqrt(mse) #root mean squared error
r2=r2_score(y_test, y_pred)
print("MAE:",mae)
print("RMSE:",rmse)
print("R2 score:",r2)

#step 8: Visualise Regression Line
plt.scatter(x_test,y_test)
plt.plot(x_test,y_pred)
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Simple Linear Regression")
plt.show()

#step 9:Multiple Linear Regression
#Feature selection
x = df[['Area_sqft','Bedrooms','Bathrooms']]
y = df['Price_Lakhs']

#Train model
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size = 0.2,random_state=42)
model_multi = LinearRegression()
model_multi.fit(x_train,y_train)
y_pred_multi = model_multi.predict(x_test)

#step 10:Evaluate Multiple Regression
print("R2 Score:", r2_score(y_test,y_pred_multi))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_multi)))

#step 11:Interpret Coeffecients
coeff_df = pd.DataFrame(
    model_multi.coef_,x.columns, columns = ['Coeffecient']
   )
print(coeff_df)

