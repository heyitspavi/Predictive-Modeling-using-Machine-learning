# Predictive Modeling Using Machine Learning

## Project Overview
This project uses supervised machine learning to predict the species of Iris flowers from four measurements.

## Objective
- Load and understand a dataset.
- Split the dataset into training and testing sets.
- Train a Random Forest Classifier.
- Evaluate model performance using accuracy and a classification report.
- Visualize results using a confusion matrix.

## Dataset
`iris_dataset.csv` contains sepal length, sepal width, petal length, petal width, and the flower species.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Files Included
- `iris_dataset.csv` - Dataset used for training and testing.
- `predictive_modeling.py` - Complete Python source code.
- `requirements.txt` - Required Python libraries.
- `PROJECT_REPORT.md` - Project report.
- `confusion_matrix.png` - Generated after running the program.
- `iris_random_forest_model.pkl` - Trained model generated after running the program.

## How to Run
1. Install Python.
2. Install the required libraries using:
   `pip install -r requirements.txt`
3. Run:
   `python predictive_modeling.py`

The program prints the model accuracy and classification report, displays the confusion matrix, and saves the trained model.

## Expected Outcome
A trained supervised learning model that predicts Iris flower species and reports its performance on test data.
