import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)


df['species'] = iris.target


df['species'] = df['species'].map({
    0: 'Setosa',
    1: 'Versicolor',
    2: 'Virginica'
})


print("First 5 Rows of Dataset:")
print(df.head())


print("\nDataset Information:")
df.info()


print("\nSummary Statistics:")
print(df.describe())

print("\nMean Values:")
print(df.mean(numeric_only=True))

print("\nMedian Values:")
print(df.median(numeric_only=True))

print("\nStandard Deviation:")
print(df.std(numeric_only=True))


df.hist(figsize=(10,8))
plt.suptitle("Histogram of Iris Dataset")
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(df['sepal length (cm)'],
            df['petal length (cm)'])

plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")
plt.title("Sepal Length vs Petal Length")
plt.show()

df['species'].value_counts().plot(kind='bar')

plt.xlabel("Species")
plt.ylabel("Count")
plt.title("Count of Iris Species")
plt.show()


print("\nDocumentation:")
print("The Iris dataset contains flower measurements.")
print("Features are:")
print("1. Sepal Length")
print("2. Sepal Width")
print("3. Petal Length")
print("4. Petal Width")

print("\nInitial Observations:")
print("- Setosa flowers have smaller petals.")
print("- Virginica flowers have larger petals.")
print("- Dataset is balanced across all species.")