import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

# Load test data
x_test = np.load('x_test.npy')
y_test = np.load('y_test.npy')

# Load trained model
model = load_model('crop_disease_model.h5')

# Number of classes
num_classes = len(np.unique(y_test))

# One-hot encode test labels
y_test_cat = to_categorical(y_test, num_classes)
# Evaluate model accuracy and loss on test set
loss, accuracy = model.evaluate(x_test, y_test_cat)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")
# Predict classes for test set
y_pred_prob = model.predict(x_test)
y_pred = np.argmax(y_pred_prob, axis=1)

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
