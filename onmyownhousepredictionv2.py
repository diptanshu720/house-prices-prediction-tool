#House prediction tool to try and predict the price of a house based on its features like square footage, number of bedrooms, and location.
# The model will be trained on a dataset of houses with known prices and features, and then used to predict the price of new houses based on their features.

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

print("Welcome to the House Price Prediction Tool!")

class LinearRegression:
    def __init__(self, lr = 0.05, n_iters = 10000):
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
loc_median = df.groupby("locality")["price_per_sqft"].transform("median")
df = df[df["price_per_sqft"] > loc_median/3]
loc_median = df.groupby("locality")["price_per_sqft"].transform("median")
df = df[df["price_per_sqft"] < loc_median*3]
print(df["locality"].nunique())
# print(df.isnull().sum())

features = ["area" , "bedroom_num", "bathroom_num", "balcony_num", "total_floors"]
cutoff_high = df["price"].quantile(0.99)
cutoff_low = df["price"].quantile(0.01)
df = df[df["price"]>cutoff_low]
df = df[df["price"]<cutoff_high]

# X_train, X_test, y_train , y_test = train_test_split(X , y, test_size=0.33, random_state=281)
train_df , test_df = train_test_split(df,test_size=0.33, random_state=42)
locality_avg = train_df.groupby("locality")["price"].mean()
train_df["locality_avg"] = train_df["locality"].map(locality_avg)
test_df["locality_avg"] = test_df["locality"].map(locality_avg).fillna(train_df["price"].mean())
locality_psf = train_df.groupby("locality")["price_per_sqft"].mean()
train_df["persqft_avg"] = train_df["locality"].map(locality_psf)
test_df["persqft_avg"] = test_df["locality"].map(locality_psf).fillna(train_df["price_per_sqft"].mean())
train_df["estimated_price"] =train_df["area"] * train_df["persqft_avg"]
test_df["estimated_price"] =test_df["area"] * test_df["persqft_avg"]

features  = features + ["locality_avg" , "estimated_price" ]

X_train = train_df[features].values
X_test = test_df[features].values
y_train = train_df["price"].values
y_test = test_df["price"].values

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0] = 1
X_train = (X_train-mean)/std
X_test = (X_test - mean)/std
regressor = LinearRegression()
regressor.fit(X_train , (y_train))
predictions = (regressor.predict(X_test))
predictions = np.maximum(predictions , 0)
predictions = np.minimum(predictions, y_train.max())
# print(np.min(predictions), np.max(predictions)) # min pred and max pred
mse = np.mean((predictions-y_test)**2)
# print (np.sqrt(mse)) # error calc

plt.scatter(y_test, predictions, alpha = 0.15)
plt.xlabel("actual price")
plt.ylabel("price prediction")
plt.title("pva")
#plt.show()

#iNPUT aREA

inp_loc = input("enter your locality ")
inp_area = float(input("enter the number of square foot (super builtup area or SBA)"))
inp_bath = int(input("enter the number of bathrooms "))
locality_avg_value = locality_avg.get(inp_loc, train_df["price"].mean())
inp_bed = int(input("enter the number of bedrooms "))
inp_balcony = int(input("enter the number of balconies "))
inp_floor = int(input("enter the number of floors(1 if simplex, 2 for duplex etc.) "))

loc_persqft = locality_psf.get(inp_loc, train_df["price_per_sqft"].mean())
estimateprice = inp_area * loc_persqft

row =row = np.array([[
    inp_area,
    inp_bed,
    inp_bath,
    inp_balcony,
    inp_floor,
    locality_avg_value,
    estimateprice
]])
row = (row - mean)/std

price = regressor.predict(row)[0]
price = max(0, min(price, y_train.max()))
print("estimated price in crores:" , price/10000000)
