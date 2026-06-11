import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


data = {
    'YearsExperience': [1,2,3,4,5,6,7,8,9,10],
    'Salary': [30000,35000,40000,45000,50000,
               55000,60000,65000,70000,75000]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)


X = df[['YearsExperience']]
y = df['Salary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


model = LinearRegression()


model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("\nPredicted Salaries:")
print(y_pred)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)


plt.figure(figsize=(8,6))

plt.scatter(X, y)

plt.plot(X, model.predict(X))

plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Simple Linear Regression")

plt.show()

print("\nDocumentation:")
print("This project uses Simple Linear Regression")
print("to predict salary based on years of experience.")

print("\nSteps Performed:")
print("1. Created dataset")
print("2. Split dataset into training and testing data")
print("3. Trained Linear Regression model")
print("4. Predicted salaries")
print("5. Evaluated model using MSE and R2 score")

print("\nObservation:")
print("Salary increases linearly with experience.")