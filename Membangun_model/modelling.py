import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
import os

# Run at seperate terminal
# mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000

# Set MLflow tracking
mlflow.set_tracking_uri("http://127.0.0.1:5000/")
mlflow.set_experiment("Submission Membangun Sistem Machine Learning - modelling")

dataset_path = "data_banknote_preprocessing.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"File tidak ditemukan: {dataset_path}")

df = pd.read_csv(dataset_path)

X = df.drop(columns="class")
y = df["class"]

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

example_input = X_train.head(5)

mlflow.sklearn.autolog()

with mlflow.start_run():
    model = LogisticRegression(max_iter=500, solver='liblinear', random_state=42)
    model.fit(X_train, y_train)

    acc = model.score(X_valid, y_valid)
    print(f"Validation Accuracy: {acc:.2f}")