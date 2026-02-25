import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score,mean_squared_error


# Data Loading
df = pd.read_csv("student_score_dataset.csv")

# print(df.info())

# Filling missing data

feature_cols = ["study_hours",
            "attendance_percentage",
            "sleep_hours",
            "previous_exam_score"]

for col in feature_cols:
    df[col].fillna(df[col].mean(), inplace=True)


# separating feature and label
X = df.drop(columns=["final_exam_score"])
y = df["final_exam_score"]


# print(df.info()

# separating data into test and train 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)

# scaling feature 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# model creating 
model = LinearRegression()
model.fit(X_train, y_train)


# predicting model

y_pred = model.predict(X_test)

print("MAE:",mean_absolute_error(y_test, y_pred))
print("R2 Score",r2_score(y_test, y_pred))
print("MSE:", mean_squared_error(y_test,y_pred))

print("predicted score :", y_pred)





