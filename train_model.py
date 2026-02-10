# import pandas as pd
# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import LabelEncoder
# import pickle

# # Load dataset
# data = pd.read_csv("Logistic_Prediction.csv")

# # Drop Loan_ID
# data.drop("Loan_ID", axis=1, inplace=True)

# # Drop rows where target is missing
# data = data.dropna(subset=["Loan_Status"])

# # Convert target
# data["Loan_Status"] = data["Loan_Status"].map({"Y": 1, "N": 0})

# # Fill missing values in FEATURES only
# for col in data.columns:
#     if col != "Loan_Status":
#         if data[col].dtype == "object":
#             data[col] = data[col].fillna(data[col].mode()[0])
#         else:
#             data[col] = data[col].fillna(data[col].median())

# # Encode categorical columns
# le = LabelEncoder()
# for col in data.columns:
#     if data[col].dtype == "object":
#         data[col] = le.fit_transform(data[col])

# # Split X and y
# X = data.drop("Loan_Status", axis=1)
# y = data["Loan_Status"]

# # Sanity check
# print("Class distribution:")
# print(y.value_counts())

# # Train model
# model = LogisticRegression(max_iter=1000)
# model.fit(X, y)

# # Save model
# pickle.dump(model, open("model.pkl", "wb"))

# print("✅ model.pkl created successfully")



# import pandas as pd
# import pickle
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import LabelEncoder

# # Load dataset
# df = pd.read_csv("Logistic_Predictor.csv")
# print(df.columns)

# # Handle missing values
# df.fillna(method="ffill", inplace=True)

# # Encode categorical columns
# le = LabelEncoder()
# for col in df.select_dtypes(include="object"):
#     df[col] = le.fit_transform(df[col])

# # Split features and target
# X = df.drop("Loan_Status", axis=1)
# y = df["Loan_Status"]

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Train model
# model = LogisticRegression(max_iter=1000)
# model.fit(X_train, y_train)

# # Save model
# pickle.dump(model, open("model.pkl", "wb"))
# print("✅ model.pkl created successfully")





# import pandas as pd
# import pickle
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression
# from sklearn.preprocessing import LabelEncoder

# # Load dataset
# df = pd.read_csv("Logistic_Predictor.csv")

# # Clean column names
# df.columns = df.columns.str.strip().str.lower()

# # Handle missing values
# df.ffill(inplace=True)

# # Encode categorical columns
# le = LabelEncoder()
# for col in df.select_dtypes(include="object"):
#     if col != "loan_status":
#         df[col] = le.fit_transform(df[col])

# # Features and target
# X = df.drop("loan_status", axis=1)
# y = df["loan_status"]

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # Train model
# model = LogisticRegression(max_iter=1000)
# model.fit(X_train, y_train)

# # Save model
# pickle.dump(model, open("model.pkl", "wb"))
# print("✅ model.pkl created successfully")



import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Logistic_Predictor.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Handle missing values
df.ffill(inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include="object"):
    df[col] = le.fit_transform(df[col])

# Drop target and useless ID column
X = df.drop(["loan_status", "loan_id"], axis=1)
y = df["loan_status"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("✅ model.pkl created successfully")
print("✅ Number of features:", X.shape[1])