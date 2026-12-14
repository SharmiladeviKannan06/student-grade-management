import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Step 1: Create dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "marks": [32, 38, 45, 52, 60, 67, 74, 81]
}
df = pd.DataFrame(data)

# Step 2: Inspect dataset
print("Student Marks Dataset:")
print(df)

print("\nDataset Description:")
print(df.describe())

# Step 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Select X and y
X = df[["study_hours"]]
y = df["marks"]

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 6: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Predict test data
y_pred = model.predict(X_test)

# Step 8: Evaluate model
error = mean_absolute_error(y_test, y_pred)

print("\nActual Marks:")
print(list(y_test))

print("\nPredicted Marks:")
print(y_pred)

print("\nMean Absolute Error:", error)

# Step 9: Predict new student marks
new_hours = pd.DataFrame({"study_hours": [5]})
prediction = model.predict(new_hours)

print("\nPredicted marks for 5 study hours:", prediction[0])

# Step 10: Visualize results
plt.scatter(X, y, label="Actual Marks")
plt.plot(X, model.predict(X), color="red", label="Regression Line")

plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.show()