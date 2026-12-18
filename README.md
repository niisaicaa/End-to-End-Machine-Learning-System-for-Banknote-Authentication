# End-to-End Machine Learning System for Banknote Authentication

An end-to-end **Machine Learning Operations (MLOps)** project that demonstrates how a banknote-authentication classification model can be developed, tracked, automated, packaged, served, and monitored.

The project uses the **Banknote Authentication** dataset from the UCI Machine Learning Repository and brings together machine learning development and operational workflows. Rather than focusing only on model training, this project explores the processes required to manage a machine learning system throughout its lifecycle.

## Project Overview

Machine learning models are not complete once training and evaluation are finished. They also need reproducible workflows, experiment tracking, a consistent execution environment, an inference mechanism, and monitoring after deployment.

This project applies MLOps practices to a binary classification use case: predicting the class of a banknote sample from numerical features extracted from its image.

The project brings together the following components:

- **Data preprocessing and workflow automation** to prepare data for model development.
- **Model development and experiment tracking** using MLflow.
- **Workflow automation** using GitHub Actions.
- **Containerization** using Docker, including the published image `niisaicaa/banknote-mlflow`.
- **Model inference/serving** through the project's inference component.
- **Monitoring and observability** using Prometheus and Grafana.

> **Project scope:** The dataset contains pre-extracted numerical image features. This project classifies those feature values; it does not directly inspect or authenticate a newly uploaded banknote photograph.

## Dataset

**Source:** [UCI Machine Learning Repository – Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication)  
**Dataset DOI:** [10.24432/C55P57](https://doi.org/10.24432/C55P57)  
**Creator:** Volker Lohweg  
**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

The dataset contains **1,372 instances**, four continuous input features, and one integer target variable. The features were extracted from images of genuine and forged banknote-like specimens using a Wavelet Transform.

### Input Features

| Feature | Description |
|---|---|
| `variance` | Variance of the Wavelet-transformed image |
| `skewness` | Skewness of the Wavelet-transformed image |
| `curtosis` | Curtosis of the Wavelet-transformed image |
| `entropy` | Entropy of the image |
| `class` | Integer target label used for classification |

The class values are treated as target labels. Refer to the UCI dataset documentation and the project's code for the exact class-label interpretation used in the implementation.

## MLOps Workflow

The project is organized around several stages of the machine learning lifecycle.

### 1. Data Preprocessing

The preprocessing stage prepares the Banknote Authentication data before model training. The project includes a GitHub Actions workflow named `preprocessing.yml` for automating the preprocessing workflow.

### 2. Model Development and Experiment Tracking

Model development is handled through the training code, including `modelling.py`. MLflow is used to record experiment information and make model development more traceable.

Depending on the configured training run, MLflow can be used to organize:

- Model parameters and configuration.
- Evaluation metrics.
- Model and supporting artifacts.
- Experiment runs for comparison.

This makes it easier to review training experiments rather than relying only on output printed in a terminal.

### 3. Workflow Automation with GitHub Actions

GitHub Actions is used to automate the preprocessing workflow defined in the repository. This helps make the relevant workflow repeatable when its configured trigger conditions are met.

### 4. Containerization with Docker

Docker is used to package the project environment so that the application can be run in a containerized environment.

The project image is published under the following Docker Hub repository:

- **Docker Hub image:** [`niisaicaa/banknote-mlflow`](https://hub.docker.com/r/niisaicaa/banknote-mlflow)

Containerization helps reduce differences between the development environment and the environment used to run the application.

### 5. Model Inference and Serving

The repository includes an inference component (`inference.py`) for working with the trained model during prediction. This stage connects the trained model with the process that receives input features and produces a classification result.

The expected input consists of the four numerical features in the same order and representation used during model development:

1. Variance
2. Skewness
3. Curtosis
4. Entropy

Input preprocessing at inference time must remain consistent with the preprocessing applied during training.

### 6. Monitoring with Prometheus and Grafana

Prometheus and Grafana are used as part of the project's monitoring and observability work:

- **Prometheus** collects and stores metrics exposed by the monitored service or exporter.
- **Grafana** provides dashboards for visualizing the collected metrics.

Monitoring is important because model serving involves more than prediction quality. Operational indicators such as request activity, response time, and service availability can also help assess the behavior of an inference service.

## High-Level Architecture

```mermaid
flowchart TD
    A[UCI Banknote Authentication Dataset] --> B[Data Preprocessing]
    B --> C[Model Training]
    C --> D[MLflow Experiment Tracking]
    D --> E[Model Artifact]
    E --> F[Docker Container]
    F --> G[Model Inference / Serving]
    G --> H[Prometheus]
    H --> I[Grafana Dashboard]
    J[GitHub Actions] --> B
```

The diagram summarizes the main workflow conceptually. Exact execution order and automation triggers depend on the configuration in the repository.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MLflow | Experiment tracking and model lifecycle management |
| GitHub Actions | Workflow automation |
| Docker | Containerization |
| Prometheus | Metrics collection |
| Grafana | Metrics visualization and monitoring |

Additional Python packages and supporting tools are defined by the project dependency files.

## Repository Components

The following components are referenced in the project workflow:

| Component | Purpose |
|---|---|
| `modelling.py` | Model training and MLflow experiment logging |
| `inference.py` | Model inference workflow |
| `preprocessing.yml` | GitHub Actions preprocessing workflow |
| Docker image `niisaicaa/banknote-mlflow` | Containerized project environment |

See the repository directory structure and configuration files for the complete list of scripts and supporting assets.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/niisaicaa/Membangun-Sistem-Machine-Learning-Banknote-Authentication.git
cd Membangun-Sistem-Machine-Learning-Banknote-Authentication
```

### 2. Set Up the Python Environment

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies using the repository's dependency file:

```bash
pip install -r requirements.txt
```

If a component has its own dependency or environment configuration, follow the instructions in that component's directory.

### 3. Run Model Development

The model training component is available as `modelling.py`. Run it from the directory containing the script and its required configuration/data files:

```bash
python modelling.py
```

The exact parameters, data paths, and MLflow tracking configuration should follow the values defined in the script and project configuration.

### 4. Run Inference

The inference component is provided in `inference.py`:

```bash
python inference.py
```

Provide input data in the format expected by the script. If the inference service is containerized or exposed through an API, use the port and runtime configuration defined in the repository.

### 5. Run the Docker Image

Pull the published image:

```bash
docker pull niisaicaa/banknote-mlflow
```

The container's run command and port mapping depend on the serving configuration. Refer to the Dockerfile and serving setup in the repository before starting the container.

## Evaluation and Results

Model evaluation should be reviewed together with the corresponding MLflow runs and saved artifacts. This README does not include a fixed accuracy or other performance score because a verified evaluation output was not available when this document was prepared.

When publishing results, consider reporting the following metrics where they are available:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

For an end-to-end system, it is also useful to report operational measurements from the monitoring setup, such as request throughput and inference latency, when those metrics are collected by the project.

## Project Learning Outcomes

This project provides practical experience with:

- Structuring a machine learning workflow beyond a standalone notebook.
- Managing model experiments with MLflow.
- Automating data preparation workflows with GitHub Actions.
- Packaging machine learning components with Docker.
- Separating model training from inference.
- Observing a running service using Prometheus and Grafana.
- Considering reproducibility and maintainability across the machine learning lifecycle.

## Limitations and Future Improvements

Potential improvements for a more robust system include:

- Add automated tests for preprocessing, model loading, and prediction behavior.
- Ensure preprocessing transformations are identical during training and inference.
- Track dataset and model versions to improve reproducibility.
- Add input validation and clear error handling to the inference component.
- Monitor model quality and data drift in addition to service-level metrics.
- Document the exact serving endpoint, required input schema, and Docker port mapping.
- Record verified model evaluation results and monitoring screenshots in the repository.

## Dataset Citation

Lohweg, V. (2012). *Banknote Authentication* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55P57.

The dataset is licensed under CC BY 4.0. Please provide appropriate attribution when redistributing or adapting it.

---

This project is intended for educational and portfolio purposes. It demonstrates an MLOps workflow around a banknote-authentication classification task and should not be treated as a certified financial or security authentication product.
