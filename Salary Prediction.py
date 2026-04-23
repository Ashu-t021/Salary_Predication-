# ================================
# SALARY PREDICTION (FIXED VERSION)
# ================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
#from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv(r"C:\Users\Ashu\OneDrive\Documents\python\ds\Salary_Prediction\Salary_Data.csv")

print("\nMissing Values BEFORE cleaning:")
print(data.isnull().sum())

# 🔥 STEP 1: Remove rows where Salary is missing (IMPORTANT)
data = data.dropna(subset=['Salary'])

# 🔥 STEP 2: Fill remaining missing values
data = data.ffill()

print("\nMissing Values AFTER cleaning:")
print(data.isnull().sum())

# Encode categorical data
le_gender = LabelEncoder()
le_edu = LabelEncoder()
le_job = LabelEncoder()

data['Gender'] = le_gender.fit_transform(data['Gender'])
data['Education Level'] = le_edu.fit_transform(data['Education Level'])
data['Job Title'] = le_job.fit_transform(data['Job Title'])

# Features and target
X = data[['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience']]
y = data['Salary']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

print("\nModel trained successfully ✅")

# Accuracy
y_pred = model.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))

# Graph
plt.scatter(data['Years of Experience'], y)
plt.plot(data['Years of Experience'], model.predict(X))
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.title("Salary Prediction")
plt.show()

# Prediction
print("\n--- Prediction ---")

age = float(input("Enter Age: "))
gender = input("Enter Gender (Male/Female): ")
edu = input("Enter Education (Bachelor's/Master's/PhD): ")
print("\nAvailable Job Titles:")
print(le_job.classes_)
job = input("Enter Job Title: ")
exp = float(input("Enter Years of Experience: "))

# Encode input
# Normalize input
gender = gender.capitalize()
edu = edu.capitalize()
# Fix job title matching
job_input = job.strip().lower()

# Find closest match from dataset
job_list = list(le_job.classes_)
job_dict = {j.lower(): j for j in job_list}

if job_input in job_dict:
    job = job_dict[job_input]
else:
    print("❌ Invalid Job Title! Choose from list above.")
    exit()

# Encode
gender = le_gender.transform([gender])[0]
edu = le_edu.transform([edu])[0]
job = le_job.transform([job])[0]

# Predict

input_data = pd.DataFrame([[age, gender, edu, job, exp]],
                          columns=['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience'])

result = model.predict(input_data)

print("Predicted Salary:", result[0])


#30,Male,Bachelor's,Data Analyst,5,160000
#32,Male,Bachelor's,Software Engineer,8,190000