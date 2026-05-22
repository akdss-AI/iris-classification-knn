# Iris Flower Classification using KNN

## Project Overview
This project is a supervised machine learning classification system built using the K-Nearest Neighbors (KNN) algorithm.

The model predicts Iris flower species based on flower measurements such as:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

---

## Technologies Used
- Python
- NumPy
- Scikit-learn

---

## Machine Learning Concepts Used
- Dataset Handling
- Feature Extraction
- Train/Test Split
- Feature Scaling
- K-Nearest Neighbors (KNN)
- Model Training
- Prediction
- Accuracy Evaluation
- Confusion Matrix
- F1 Score

---

## Dataset
This project uses the built-in Iris dataset provided by Scikit-learn.

The dataset contains:
- 150 flower samples
- 3 flower classes
- 4 numerical features

---

## Project Workflow

1. Load Dataset
2. Extract Features and Labels
3. Split Dataset into Training and Testing Sets
4. Scale Features using StandardScaler
5. Train KNN Classifier
6. Predict Test Data
7. Evaluate Model Performance

---

## How to Run

Install required libraries:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

## Output
The program displays:
- Accuracy Score
- F1 Score
- Confusion Matrix

---

## Future Improvements
- Add manual user input prediction
- Add data visualization
- Experiment with different K values
- Compare multiple ML algorithms