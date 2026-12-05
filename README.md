
# California Housing Price Prediction
## Decision Tree Regression

## 1. Project Overview

This project implements a Decision Tree Regression model
using the California Housing dataset from Scikit-learn.

The objective is to predict median house values based on
housing and geographical features.

The project includes:
- Data preprocessing
- 5-fold cross-validation
- Hyperparameter tuning using GridSearchCV
- Model evaluation
- Model saving using Joblib
- Streamlit web application

## 2. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Git and GitHub

## 3. Project Structure

California-Housing-Regression/
|
|-- train_model.py
|-- app.py
|-- model.joblib
|-- requirements.txt
|-- README.md
|-- .gitignore

## 4. Prerequisites

- Python 3.11 or later
- Git (optional)

## 5. Setup Instructions

### Step 1: Clone the repository

git clone (https://github.com/vinujih/California-Housing-Regression.git)

### Step 2: Navigate to the project folder

cd California-Housing-Regression

### Step 3: Create a virtual environment

python -m venv .venv

### Step 4: Activate the environment

Windows PowerShell:

.venv\Scripts\Activate.ps1

### Step 5: Install dependencies

pip install -r requirements.txt

## 6. Train the Machine Learning Model

Execute:

python train_model.py

The training script will:

- Load the California Housing dataset.
- Prepare features and target variables.
- Build preprocessing pipelines.
- Perform 5-fold cross-validation.
- Perform GridSearchCV.
- Evaluate the model using MSE, RMSE, MAE and R2.
- Train the final model using the complete dataset.
- Save the trained model as model.joblib.

An internet connection is required when downloading
the dataset for the first time.

## 7. Run the Streamlit Application

After training the model, execute:

streamlit run app.py

Open the local URL displayed in the terminal.

Usually:

http://localhost:8501

## 8. Model Evaluation

The model is evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R2)

The results are displayed in the terminal after
running train_model.py.

## 9. Model Persistence

The final trained model is saved using Joblib.

File: model.joblib

The Streamlit application loads this saved model
to generate predictions.

## 10. Dataset Information

Dataset: California Housing

Source: Scikit-learn

Target variable: MedHouseVal

Features:
- MedInc
- HouseAge
- AveRooms
- AveBedrms
- Population
- AveOccup
- Latitude
- Longitude

Target values are expressed in units of $100,000.

## 11. GitHub Repository

Repository URL:

https://github.com/vinujih/California-Housing-Regression.git

## 12. Notes

This project is developed for educational purposes.
Predictions are based on the California Housing dataset
and should not be treated as current real-estate valuations.
