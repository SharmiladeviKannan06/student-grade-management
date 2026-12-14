import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# STEP 1 - CREATE SAMPLE DATASET

data = {
    'Study_Hours': [2, 4, 5, 1, 6, 3, 7, 4],
    'Attendance': [65, 80, 90, 55, 95, 75, 98, 82],
    'Department': ['IT', 'CSE', 'IT', 'ECE',
                   'IT', 'ECE', 'CSE', 'CSE'],
    'Marks': [55, 72, 88, 45, 92, 68, 96, 78]
}

df = pd.DataFrame(data)

print("STEP 1: SAMPLE DATASET")
print(df)


# STEP 2 - INSPECT THE DATASET

print("\nSTEP 2: INSPECT DATASET")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nStatistical summary:")
print(df.describe())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())


# STEP 3 - ADD MISSING DATA

df.loc[2, 'Attendance'] = None

print("\nSTEP 3: MISSING DATA")
print("Missing values before handling:")
print(df.isnull().sum())


# STEP 4 - SEPARATE FEATURES AND TARGET

X = df.drop(columns=['Marks'])
y = df['Marks']

print("\nSTEP 4: FEATURES AND TARGET")
print("X columns:", X.columns.tolist())
print("Y values:", y.tolist())


# STEP 5 - SPLIT TRAINING AND TESTING DATA

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("\nSTEP 5: TRAIN TEST SPLIT")
print("Training data:", X_train.shape, y_train.shape)
print("Testing data:", X_test.shape, y_test.shape)


# STEP 6 - HANDLE MISSING VALUES, ENCODE DEPARTMENT
# AND SCALE NUMERIC FEATURES

numeric_cols = ['Study_Hours', 'Attendance']
categorical_cols = ['Department']

numeric_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_pipeline, numeric_cols),
    ('cat', categorical_pipeline, categorical_cols)
])

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# STEP 7 - DISPLAY PROCESSED DATA

print("\nSTEP 6 & 7: PREPROCESSED DATA")

feature_names = preprocessor.get_feature_names_out()

train_result = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

test_result = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

print("\nProcessed Training Data:")
print(train_result)

print("\nProcessed Testing Data:")
print(test_result)

print("\nFinal Target Training Values:")
print(y_train.tolist())

print("\nFinal Target Testing Values:")
print(y_test.tolist())

print("\nPROJECT COMPLETED SUCCESSFULLY!")