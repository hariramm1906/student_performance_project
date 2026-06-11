import pandas as pd
from sklearn.linear_model import LogisticRegression

# Read the dataset
data = pd.read_csv("student_data.csv")

# Input and output
X = data[["Study Hours"]]
y = data["Result"]

# Train the model
model = LogisticRegression()
model.fit(X, y)

# Predict for 5 study hours
prediction = model.predict([[5]])

if prediction[0] == 1:
    print("The student is likely to PASS")
else:
    print("The student is likely to FAIL")