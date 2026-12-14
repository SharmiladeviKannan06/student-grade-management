import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Create dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8, 2, 3,
                    5, 6, 7, 8, 1, 4, 6, 7, 3, 8],

    "attendance": [40, 50, 55, 60, 70, 80, 90, 95, 45, 55,
                   75, 85, 90, 98, 30, 65, 80, 95, 50, 90],

    "previous_marks": [20, 30, 35, 40, 55, 65, 75, 85, 25, 35,
                       60, 70, 80, 90, 15, 45, 65, 85, 30, 95],

    "passed": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0,
               1, 1, 1, 1, 0, 0, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# Step 2: Display dataset
print("Student Dataset:")
print(df)

# Step 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Select features and target
X = df[["study_hours", "attendance", "previous_marks"]]
y = df["passed"]

# Step 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Step 6: Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# Step 7: Predict test data
y_pred = model.predict(X_test)

# Step 8: Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\nActual Results:")
print(list(y_test))

print("\nPredicted Results:")
print(list(y_pred))

print("\nAccuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 9: Predict a new student
new_student = pd.DataFrame({
    "study_hours": [6],
    "attendance": [85],
    "previous_marks": [70]
})

prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

if prediction[0] == 1:
    print("\nStudent Result: PASS")
else:
    print("\nStudent Result: FAIL")

print("Pass Probability:", probability[0][1])