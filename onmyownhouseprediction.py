#House prediction tool to try and predict the price of a house based on its features like square footage, number of bedrooms, and location.
# The model will be trained on a dataset of houses with known prices and features, and then used to predict the price of new houses based on their features.

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("Welcome to the House Price Prediction Tool!")

class LinearRegression:
    def __init__(self, lr = 0.02, n_iters = 1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = 0

    def fit(self, X ,y):
        n_samples , n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range((self.n_iters)):
            predictedprice = np.dot(X ,self.weights) + self.bias
            error = (predictedprice-y)

            dw=(2/n_samples) * np.dot(X.T, error)

            db = (2/n_samples) * np.sum(error)

            self.weights -= self.lr*dw
            self.bias-= self.lr * db

        return self

    def predict(self, X):
        return np.dot(X , self.weights) + self.bias
    

df= pd.read_csv("houseprices_mumbai.csv")
print(df.isnull().sum())

features = ["area" , "bedroom_num", "bathroom_num", "balcony_num", "area", "total_floors", "latitude", "longitude"]
X = df[features].values 
y= df["price"].values

X_train, X_test, y_train , y_test = train_test_split(X , y, test_size=0.33, random_state=42)
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train = (X_train-mean)/std
X_test = (X_test - mean)/std
regressor = LinearRegression()
regressor.fit(X_train , y_train)
predictions = regressor.predict(X_test)
mse = np.mean((predictions-y_test)**2)
print (np.sqrt(mse))

plt.scatter(y_test, predictions, alpha = 0.3)
plt.xlabel("actual price")
plt.ylabel("price prediction")
plt.title("pva")
plt.show()