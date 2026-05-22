# iris - classification-knn
# importing Libraries 
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score 
from sklearn.metrics import  confusion_matrix
from sklearn.metrics import accuracy_score
# loading the dataset
iris = load_iris()
# Extracting features and labels 
X=iris.data
y=iris.target
# splitting the dataset into training and testing sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# feature scaling
scaler = StandardScaler()
X_train=scaler.fit_transform(X_train)
# scaling of test data
X_test=scaler.transform(X_test)
# training the KNN classifier
model=KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
# making predictions
predictions=model.predict(X_test)
# evaluating the model
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test,predictions, average='weighted')
cm = confusion_matrix(y_test, predictions)
# printing the results
print("Accuracy:", accuracy)
print("F1 Score:", f1)
print("Confusion Matrix:")
print(cm)