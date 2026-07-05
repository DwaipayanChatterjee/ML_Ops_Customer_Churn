# 📊 Telco Customer Churn Prediction | End-to-End MLOps Project

## Project Overview

This project demonstrates the design, development, and deployment of a **production-grade Machine Learning application** for predicting customer churn in the telecommunications industry.

The solution follows an end-to-end MLOps workflow, covering every stage of the machine learning lifecycle—from data ingestion and feature engineering to model training, experiment tracking, containerization, cloud deployment, and continuous delivery.

The trained model is exposed through a **FastAPI REST API** and an interactive **Gradio web interface**, both deployed on **AWS ECS Fargate** behind an **Application Load Balancer**, making the solution scalable, reproducible, and production-ready.

---

# Business Problem

Customer churn is one of the biggest challenges faced by telecom providers.

Losing an existing customer is significantly more expensive than acquiring a new one. By proactively identifying customers who are likely to churn, businesses can launch targeted retention campaigns, reduce revenue loss, and improve customer satisfaction.

This project builds an automated ML system capable of predicting churn in real time while demonstrating modern MLOps engineering practices.

---

# Business Value

- Predict high-risk customers before they leave.
- Enable proactive customer retention strategies.
- Deliver predictions through a production-ready REST API.
- Provide a web interface for business users.
- Track every experiment using MLflow.
- Automate deployment through CI/CD pipelines.
- Deploy scalable inference services on AWS.

---

# Solution Architecture

The project implements a complete machine learning pipeline consisting of:

- Data Ingestion
- Data Validation
- Data Preprocessing
- Feature Engineering
- Hyperparameter Optimization (Optuna)
- Model Training (XGBoost)
- Model Evaluation
- MLflow Experiment Tracking
- Model Serving using FastAPI
- Gradio Web Interface
- Docker Containerization
- GitHub Actions CI/CD
- AWS ECS Fargate Deployment

---

# Technologies Used

| Category | Technology |
|----------|------------|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | XGBoost, Scikit-Learn |
| Hyperparameter Tuning | Optuna |
| Data Validation | Great Expectations |
| Experiment Tracking | MLflow |
| API Framework | FastAPI |
| UI | Gradio |
| Containerization | Docker |
| Cloud Platform | AWS ECS Fargate |
| Load Balancer | AWS Application Load Balancer |
| Monitoring | Amazon CloudWatch |
| CI/CD | GitHub Actions |

---

# Key Features

### Production ML Pipeline

- Modular pipeline architecture
- Abstract class-based design
- Feature engineering pipeline
- Data validation
- Model evaluation
- Hyperparameter tuning

---

### Experiment Tracking

MLflow is used to track:

- Model parameters
- Training metrics
- Recall
- Accuracy
- Serialized models
- Dataset metadata

This enables complete experiment reproducibility.

---

### Model Serving

The trained model is deployed using FastAPI.

Available endpoints:

- **GET /** — Health Check
- **POST /predict** — Customer Churn Prediction

---

### Web Interface

A Gradio interface is mounted alongside the FastAPI application, allowing users to perform predictions directly from their browser without writing any code.

---

### Containerization

The entire application is packaged into a Docker container containing:

- FastAPI Application
- Gradio UI
- Trained ML Model
- Feature Metadata
- Dependencies

The container is served using Uvicorn.

---

### Cloud Deployment

The Docker image is deployed on **AWS ECS Fargate**, providing a fully managed, serverless container platform.

Infrastructure includes:

- ECS Cluster
- ECS Service
- Fargate Tasks
- Application Load Balancer
- Target Groups
- Security Groups
- CloudWatch Logs

---

### CI/CD Pipeline

Every push to the **main** branch automatically:

1. Builds the Docker image
2. Pushes the image to Docker Hub
3. Deploys the latest container to AWS ECS (optional)
4. Triggers a rolling deployment

This enables automated and repeatable releases.

---

# Deployment Workflow

```text
Developer Pushes Code
          │
          ▼
 GitHub Actions CI/CD
          │
          ▼
 Docker Image Build
          │
          ▼
 Push to Docker Hub
          │
          ▼
 AWS ECS Fargate
          │
          ▼
 Application Load Balancer
          │
     ┌────┴────┐
     ▼         ▼
 FastAPI     Gradio UI
```

---

# Challenges Faced

## 1. ALB Health Check Failures

### Issue

The ECS tasks were repeatedly marked unhealthy by the Application Load Balancer.

### Root Cause

- Incorrect health-check endpoint
- Port mismatch between ALB and container

### Resolution

- Added a dedicated `GET /` health endpoint.
- Configured ALB Listener on **Port 80**.
- Forwarded requests to ECS Target Group on **Port 8000**.
- Updated the Target Group health check path.

---

## 2. Docker Import Errors

### Issue

```
ModuleNotFoundError: serving
```

### Root Cause

The application source directory was not included in the Python module search path.

### Resolution

- Configured `PYTHONPATH=/app/src`
- Updated the Uvicorn entrypoint to:

```
src.app.main:app
```

---

## 3. ALB Not Reachable

### Issue

The public ALB DNS endpoint timed out.

### Root Cause

Incorrect Security Group configuration.

### Resolution

- ALB Security Group allows inbound HTTP (80)
- ECS Task Security Group allows inbound traffic only from the ALB
- Outbound traffic enabled

---

## 4. ECS Deployment Using Old Image

### Issue

New Docker images were pushed but ECS continued running an older revision.

### Resolution

Forced a new ECS deployment after publishing the updated Docker image.

---

## 5. MLflow Model Loading Errors

### Issue

```
No runs found in experiment
```

### Root Cause

Inference and training pipelines referenced different MLflow experiment paths.

### Resolution

- Standardized experiment naming
- Logged models consistently
- Added fallback loading for local development

---

## 6. Local vs Production Artifact Paths

### Issue

MLflow artifact locations differed between local development and Docker containers.

### Resolution

Implemented environment-aware model loading:

- Local Development

```
./mlruns/.../artifacts/model
```

- Production

```
/app/model
```

---

# Project Highlights

- End-to-end Machine Learning pipeline
- Production-ready software architecture
- Object-Oriented Design using Abstract Classes
- Feature engineering consistency between training and inference
- MLflow experiment tracking
- Automated hyperparameter optimization
- Dockerized deployment
- FastAPI inference service
- Gradio web interface
- GitHub Actions CI/CD
- AWS ECS Fargate deployment
- Application Load Balancer integration
- CloudWatch monitoring
- Scalable and reproducible MLOps workflow

---

# Future Improvements

- Model Registry with MLflow
- Blue-Green Deployments
- Canary Deployments
- Feature Store Integration
- Drift Detection
- Automated Retraining
- Model Monitoring Dashboard
- Prometheus & Grafana Metrics
- Terraform Infrastructure as Code
- Kubernetes Deployment
- Authentication & Authorization
- Batch Inference Pipeline

---

# Conclusion

This project demonstrates how to transition a machine learning model from experimentation to a fully operational production system. By combining modern MLOps practices—including modular pipeline design, experiment tracking, automated CI/CD, containerization, and cloud deployment—it provides a scalable, maintainable, and enterprise-ready solution for real-time customer churn prediction.