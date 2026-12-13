import pandas as pd
import matplotlib.pyplot as plt

# Sample Student Dataset
data = {
    "Name": ["Arun", "Bala", "Divya", "Kavi", "Ravi",
             "Priya", "Ram", "Meena"],
    "Department": ["CSE", "IT", "CSE", "ECE",
                   "IT", "ECE", "CSE", "IT"],
    "Marks": [85, 78, 90, 65, 72, 88, 95, 80],
    "Study_Hours": [5, 4, 6, 3, 4, 7, 8, 5]
}

df = pd.DataFrame(data)

print("Student Dataset:")
print(df)

# 1. Marks Histogram
plt.figure(figsize=(6, 4))
plt.hist(df["Marks"], bins=5, edgecolor="black")
plt.title("Marks Histogram")
plt.xlabel("Marks")
plt.ylabel("Number of Students")
plt.show()

# 2. Department-wise Average Marks
avg_marks = df.groupby("Department")["Marks"].mean()

plt.figure(figsize=(6, 4))
avg_marks.plot(kind="bar")
plt.title("Department-wise Average Marks")
plt.xlabel("Department")
plt.ylabel("Average Marks")
plt.show()

# 3. Study Hours vs Marks Scatter Plot
plt.figure(figsize=(6, 4))
plt.scatter(df["Study_Hours"], df["Marks"])
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()

# 4. Marks Box Plot
plt.figure(figsize=(6, 4))
plt.boxplot(df["Marks"])
plt.title("Marks Box Plot")
plt.ylabel("Marks")
plt.show()

print("All Visualizations Completed Successfully!")