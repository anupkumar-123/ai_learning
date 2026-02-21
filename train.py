import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

#Load dataset
iris = load_iris()
x = iris.data
y = iris.target

#Train test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

#Model
model = RandomForestClassifier()
model.fit(x_train, y_train)

#Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved successfully")