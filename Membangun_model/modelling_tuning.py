import pandas as pd
import dagshub
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import joblib
import json
import os

dagshub.init(
    repo_owner="niisaicaa",
    repo_name="Eksperimen_SML_Anisa",
    mlflow=True
)

mlflow.set_experiment("Modelling_tuning - Advanced")

df = pd.read_csv("data_banknote_preprocessing.csv")

X = df.drop(columns="class")
y = df["class"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

example_input = X_train.head(5)

param_grid = {
    "C": [0.1, 1, 10],
    "solver": ["liblinear"]
}

grid = GridSearchCV(
    LogisticRegression(max_iter=500),
    param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

with mlflow.start_run():
    mlflow.log_params(grid.best_params_)

    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    mlflow.log_metric("accuracy", acc)

    os.makedirs("model", exist_ok=True)

    # confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    plt.imshow(cm)
    plt.savefig("model/confusion_matrix.png")
    mlflow.log_artifact("model/confusion_matrix.png")

    # classification report
    report = classification_report(y_val, y_pred, output_dict=True)
    with open("model/classification_report.json", "w") as f:
        json.dump(report, f)
    mlflow.log_artifact("model/classification_report.json")

    # sample input
    example_input.to_csv("model/sample_input.csv", index=False)
    mlflow.log_artifact("model/sample_input.csv")

    joblib.dump(best_model, "model/model.pkl")
    mlflow.log_artifact("model/model.pkl")

    mlflow.sklearn.log_model(best_model, "model", input_example=example_input)