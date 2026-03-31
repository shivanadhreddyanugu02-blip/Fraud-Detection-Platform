# Fraud Detection Platform

## Project Summary

This project is a **solo end-to-end fraud detection platform** that I built to demonstrate how a real-world **data engineering** and **machine learning** workflow can be designed, implemented, and exposed through an application interface.

The platform simulates a **real-time transaction scoring system**. It starts by generating transaction data, processes and enriches that data with engineered features, scores each transaction using a trained **machine learning model**, and then creates a readable explanation for the result. The final output is exposed through a **FastAPI** service and stored for later review.

The main idea behind this project was to build something that shows more than just model training. I wanted to show how different parts of a production-style system work together, including **data ingestion**, **feature engineering**, **batch and real-time style processing**, **prediction serving**, **experiment tracking**, and **explainability**.

Even though this project runs locally, the structure reflects patterns that are commonly used in larger **cloud-native** and **production-grade** systems.

---

## Why I Built This Project

Fraud detection is a common problem in areas like **banking**, **payments**, **risk analytics**, and **insurance**. In many real systems, suspicious activity is often detected too late because processing happens in batches or is not connected to a proper scoring pipeline.

I built this project to simulate how a modern fraud detection workflow could work from end to end. Instead of focusing only on one part, like the model or the API, I wanted to build a full solution that can:

- ingest transaction data,
- transform it into meaningful features,
- score it with a machine learning model,
- explain the result in plain language,
- store the scored output,
- and expose everything through an API.

This makes the project a good example of how **data engineering** and **machine learning engineering** come together in one practical workflow.

---

## Project Goals

The main goals of this project were to:

- build a clean and modular **fraud detection system**,
- simulate **streaming-style ingestion**,
- apply **feature engineering** on transaction data,
- train and use a **classification model** for fraud scoring,
- generate simple **human-readable explanations**,
- expose predictions through a **REST API**,
- support both **batch** and **real-time style** workflows,
- and organize the code in a way that feels close to a real project.

---

## High-Level Flow

At a high level, the project works like this:

**Transaction Generation → Streaming Consumer → Feature Engineering → Model Scoring → Explainability → Storage → API / Summary / Dashboard**

Each part is organized into its own module, which makes the project easier to read, test, and extend.

---

## Repository Structure

```text
fraud-detection-platform/
│
├── api/
│   ├── __init__.py
│   └── app.py
│
├── dashboard/
│   ├── __init__.py
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── data_ingestion/
│   ├── __init__.py
│   ├── kafka_producer.py
│   └── streaming_consumer.py
│
├── data_processing/
│   ├── __init__.py
│   ├── feature_engineering.py
│   └── spark_pipeline.py
│
├── llm_module/
│   ├── __init__.py
│   ├── knowledge_base/
│   ├── explainability.py
│   └── rag_pipeline.py
│
├── ml_model/
│   ├── __init__.py
│   ├── train_model.py
│   ├── predict.py
│   └── model.pkl
│
├── mlops/
│   ├── __init__.py
│   ├── mlflow_tracking.py
│   └── pipeline.py
│
├── artifacts/
├── venv/
├── requirements.txt
└── README.md


Project Components
1. Data Ingestion

The data_ingestion module is where the transaction flow begins.

kafka_producer.py

This script creates synthetic transaction records. Even though it runs locally, I designed it to represent the role of a producer in a streaming system, similar to how data would be pushed into Kafka or Azure Event Hub.

The generated transactions include fields such as:

transaction amount,
merchant category,
payment method,
country,
device type,
account age,
failed login attempts,
recent transaction activity,
and other risk-related details.

The purpose of this script is to create realistic-looking input data for the rest of the platform.

streaming_consumer.py

This script reads the incoming transaction stream, processes new records, applies feature engineering, performs model scoring, generates explanations, and stores the results.

It is designed to simulate a streaming consumer, so it behaves like a lightweight real-time processing layer. In a larger system, this kind of logic could be handled using tools like Spark Structured Streaming, Kafka consumers, or Databricks pipelines.

2. Data Processing

The data_processing module is responsible for preparing raw data for model scoring.

feature_engineering.py

This file contains the logic for converting raw transaction data into model-ready features. Instead of using only the original fields, I derive additional features that help capture risky behavior more effectively.

Some of the main engineered features include:

event hour
night transaction flag
amount-to-average ratio
transaction velocity score
account age bucket
login risk flag
distance risk flag
amount risk flag

These features make the model more useful because fraud detection usually depends more on unusual behavior than on any single raw field.

spark_pipeline.py

This file handles the batch scoring side of the project. It reads raw transactions, enriches them using the feature engineering logic, scores them using the trained model, and saves the final results into an output file.

Even though it runs locally using Pandas, I kept the design similar to how a structured batch pipeline might look in a Spark-based system.

3. Machine Learning Layer

The ml_model module contains both training and prediction logic.

train_model.py

This script generates synthetic labeled data and trains a Random Forest Classifier using Scikit-learn.

The training flow includes:

building synthetic training data,
splitting the data into train and test sets,
encoding categorical features,
passing numeric features directly,
training the model,
evaluating accuracy and ROC-AUC,
and saving the trained model using joblib.

The final trained model is stored as model.pkl so it can be reused by the scoring layer.

predict.py

This file loads the saved model and uses it to score new transactions. It returns:

fraud probability
prediction label such as fraud or normal

This separation between training and prediction makes the design cleaner and closer to how real systems work in production.

4. Explainability Layer

The llm_module adds a lightweight explainability layer on top of the model output.

rag_pipeline.py

This module uses a simple retrieval-based approach to pull relevant fraud investigation context from a small knowledge base. It is not a full external LLM integration, but it follows the same basic idea as a RAG-style workflow:

build a query from transaction signals,
retrieve the most relevant knowledge,
and use that context to improve the explanation.
explainability.py

This file creates the final explanation text. Instead of returning only a probability score, it highlights the main reasons why a transaction was classified a certain way.

Examples of risk signals used in the explanation include:

high transaction amount,
amount much higher than recent average,
multiple failed login attempts,
international usage,
risky merchant categories,
unusual transaction timing,
and long-distance location activity.

This makes the output more understandable and more useful for business users or analysts.

5. API Layer

The api module exposes the system through FastAPI.

app.py

This file provides the REST endpoints for interacting with the platform.

Available endpoints include:

GET /
Simple endpoint to confirm that the API is running.
POST /score
Accepts a transaction payload, performs feature engineering, scores it with the model, generates an explanation, saves the result, and returns the full response.
GET /transactions/{transaction_id}
Retrieves a previously scored transaction.
GET /summary
Returns a high-level summary such as total transactions, fraud count, and average fraud probability.

Using FastAPI makes the project easy to test through Swagger UI, which is especially useful when walking through the project in a demo video.

6. MLOps Layer

The mlops module contains the orchestration and tracking logic.

mlflow_tracking.py

This script simulates basic experiment tracking by writing structured JSON logs that store model parameters, training metrics, and run details.

This is a lightweight version of the kind of tracking often done using MLflow in production.

pipeline.py

This file runs the end-to-end batch workflow. It:

trains the model,
runs batch scoring,
calculates summary statistics,
tracks the run,
and writes output artifacts.

This helps make the project feel like a complete pipeline instead of a set of unrelated scripts.

7. Dashboard Layer

The dashboard module gives a simple local visualization of the results.

dashboard.py

This script reads the stored scored transactions and shows a quick visual summary of fraud versus normal classifications. It also prints a sample of results so the user can inspect the output.

The dashboard is intentionally lightweight, but it is useful for showing how the scored output can be consumed for reporting or analysis.

Data Used in the Project

This project uses synthetic transaction data. I chose this approach so I could simulate fraud patterns in a controlled way without depending on external or restricted datasets.

The transaction data includes fields like:

transaction_id
customer_id
event_time
amount
merchant_category
payment_method
country
device_type
transaction_count_24h
avg_amount_7d
distance_from_home_km
account_age_days
failed_login_count_24h
is_international
is_high_risk_merchant

From these raw values, the project creates additional engineered features used during model scoring.

Feature Engineering Strategy

One of the strongest parts of this project is the feature engineering layer.

Fraud detection works better when the model can understand how unusual a transaction is relative to normal customer behavior. That is why I created features like:

amount_to_avg_ratio
transaction_velocity_score
is_night_transaction
login_risk_flag
distance_risk_flag
account_age_bucket

These help capture patterns that raw fields alone might miss.

Model Choice

I used a Random Forest Classifier because it is a strong and reliable model for structured tabular data. It handles non-linear relationships well and works effectively for this kind of fraud scoring use case.

The model produces a probability score, and based on that score the transaction is labeled as either fraud or normal.

Explainability Approach

I did not want the system to behave like a pure black box. Instead of returning only a number, I added a layer that explains the result in plain language.

The explanation combines:

detected transaction risk signals,
and retrieved fraud-related context from a small internal knowledge base.

This makes the project more realistic and more useful from a business perspective.

Storage Approach

The project uses a combination of local storage options:

JSONL files for stream simulation,
CSV files for batch output,
SQLite for storing scored transaction records,
and JSON artifacts for tracking training and pipeline runs.

This keeps the project simple to run locally while still reflecting how data flows through a larger system.

Example API Request

A sample request to the scoring endpoint looks like this:

{
  "transaction_id": "TXN-API-1",
  "customer_id": "CUST-1001",
  "event_time": "2026-03-31T10:30:00",
  "amount": 2450.0,
  "merchant_category": "gaming",
  "payment_method": "wallet",
  "country": "SG",
  "device_type": "web",
  "transaction_count_24h": 16,
  "avg_amount_7d": 320.0,
  "distance_from_home_km": 1800.0,
  "account_age_days": 40,
  "failed_login_count_24h": 5,
  "is_international": 1,
  "is_high_risk_merchant": 1
}

The response includes:

the original transaction values,
engineered feature values,
fraud probability,
prediction label,
and a generated explanation.
How to Run the Project
1. Create and activate a virtual environment
Windows PowerShell
py -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
2. Install dependencies
python -m pip install -r requirements.txt
3. Train the model
python .\ml_model\train_model.py

This creates the trained model.pkl file and saves training metrics.

4. Generate synthetic transactions
python .\data_ingestion\kafka_producer.py
5. Start the streaming consumer
python .\data_ingestion\streaming_consumer.py
6. Start the API
python -m uvicorn api.app:app --reload
7. Open Swagger UI
http://127.0.0.1:8000/docs
8. Run the batch pipeline
python .\mlops\pipeline.py
9. Run the dashboard
python .\dashboard\dashboard.py
Suggested Demo Flow

A simple way to demonstrate the project is:

train the model,
generate transactions,
run the consumer,
start the API,
test the /score endpoint,
review /summary,
fetch a transaction by ID,
and show the dashboard output.

This makes the project easy to walk through in a 5–10 minute video.

Technical Highlights

This project demonstrates:

Python-based pipeline development
feature engineering for fraud use cases
classification model training and inference
API-based prediction serving
real-time style scoring
batch processing
lightweight run tracking
retrieval-based explainability
SQLite-backed storage
modular code organization
Design Choices

A few design choices were intentional.

First, I kept the project lightweight and local so it can run without setting up external infrastructure like Kafka clusters or cloud services. At the same time, the code structure still reflects how these systems are usually organized in production.

Second, I used synthetic data so the project could simulate realistic fraud patterns without relying on restricted data.

Third, I used a simple retrieval-based explanation approach so the output would be easier to understand and explain during a demo.

Challenges I Solved

During development, I ran into a few practical issues related to environment setup, package imports, and model artifact creation. I addressed those by making the folders proper Python packages, setting the correct virtual environment, and ensuring generated files like model.pkl are created through the training script instead of manually.

Another challenge was simulating a streaming workflow in a simple local environment. I solved that by building a lightweight producer-consumer flow using files, which is easy to run but still shows the idea of event-driven processing.

Future Improvements

There are several ways this project could be extended in the future:

replace local ingestion with Kafka or Event Hub
move batch scoring to real PySpark or Databricks
deploy the API as a containerized service
connect experiment tracking to a real MLflow setup
use a real fraud dataset
add monitoring and drift detection
integrate a production-grade LLM
add authentication and access control
build a richer dashboard in Power BI, Looker, or Streamlit
Why This Project Is Useful

What I like about this project is that it shows more than just a machine learning model. It shows how a complete solution can be built around a business problem.

It covers the flow from raw data to engineered features, from prediction to explanation, and from internal processing to API consumption. That makes it a strong example of how data engineering and machine learning engineering work together in practice.

Final Thoughts

This Fraud Detection Platform is a complete and modular project that demonstrates how to design and build an ML-enabled application from end to end.

It brings together data ingestion, feature engineering, fraud scoring, explainability, API development, run tracking, and simple visualization in one local setup.

The project is easy to run, easy to explain, and strong enough to showcase practical engineering ability in a solo project format.