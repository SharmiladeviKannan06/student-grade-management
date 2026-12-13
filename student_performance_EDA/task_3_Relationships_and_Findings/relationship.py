import pandas as pd
import matplotlib.pyplot as plt

# Sample Student Dataset
data = {
    "Name": ["Arun", "Bala", "Divya", "Kavi", "Ravi", "Priya", "Ram", "Meena"],
    "Department": ["CSE", "IT", "CSE", "ECE", "IT", "ECE", "CSE", "IT"],
    "Marks": [85, 78, 90, 65, 72, 88, 95, 80],
    "StudyHours": [5, 4, 6, 3, 4, 7, 8, 5],
    "Attendance": [92, 85, 95, 70, 78, 90, 98, 88],
    "AssignmentScore": [88, 75, 92, 60, 70, 85, 96, 82]
}

df = pd.DataFrame(data)
print("Student Dataset:")
print(df)

# 1. Correlation Matrix
print("\n--- CORRELATION MATRIX ---")
corr = df[['StudyHours', 'Attendance', 'AssignmentScore', 'Marks']].corr()
print(corr)

# 2. Department-wise Average Marks
print("\n--- DEPARTMENT-WISE MARKS ---")
print(df.groupby('Department')['Marks'].agg(['count', 'mean', 'median']))

# 3. Unusual Observation
print("\n--- UNUSUAL OBSERVATION ---")
print("Low Marks Student:")
print(df[df['Marks'] < 70])

# 4. Findings
print("\n--- FINDINGS ---")
print("1. StudyHours vs Marks = 0.93 - Padikura hours eruna Marks eruthu")
print("2. Attendance vs Marks = 0.98 - Attendance romba mukkiyam")
print("3. AssignmentScore vs Marks = 0.98 - Assignment nalla panna Marks nalla varuthu")
print("4. CSE Dept Average 90 - Highest, IT 76.66, ECE 76.5")
print("5. LIMITATION: Only 8 students sample, itha full college ku generalize panna mudiyathu")

# 5. GRAPH 1 - Correlation Heatmap
plt.figure(figsize=(6, 5))
plt.imshow(corr, cmap='Blues')
plt.xticks(range(len(corr.columns)), corr.columns, rotation=20)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar()
plt.title("Correlation Heatmap - Task 3")
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i,j]:.2f}", ha='center', va='center', fontweight='bold')
plt.show()

# 6. GRAPH 2 - StudyHours vs Marks Scatter
plt.figure(figsize=(6, 4))
plt.scatter(df["StudyHours"], df["Marks"])
plt.title("StudyHours vs Marks")
plt.xlabel("StudyHours")
plt.ylabel("Marks")
plt.show()

# 7. GRAPH 3 - Department-wise Average Bar Chart
avg_marks = df.groupby("Department")["Marks"].mean()
plt.figure(figsize=(6, 4))
avg_marks.plot(kind="bar")
plt.title("Department-wise Average Marks")
plt.xlabel("Department")
plt.ylabel("Average Marks")
plt.show()


print("\nTask 3 Completed Successfully!")