# -*- coding: utf-8 -*-
"""
Created on Wed Feb  4 12:13:20 2026

@author: Poornima
"""

#step 1: import librarires
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error,mean_squared_error
real_score = [90,60,80,100]
predicted_score=[85,70,70,95]
mae = mean_absolute_error(real_score,predicted_score)
mse = mean_squared_error(real_score,predicted_score)
rmse = np.sqrt(mse)
print("MAE : On avg of by:",mae)
print("MSE : Square mistake value:",mse)
print("RMSE: Final Realistic error:",rmse)
