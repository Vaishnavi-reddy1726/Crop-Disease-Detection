import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model('crop_disease_model.h5')

# Define class names in the same order as during training
class_names = ['Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_healthy', 'Tomato_Late_blight', 'Tomato_Target_Spot']

def preprocess_image(img_path, img_size=128):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (img_size, img_size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # Add batch dimension
    return img
def predict_image_class(img_path):
    img = preprocess_image(img_path)
    preds = model.predict(img)
    class_idx = np.argmax(preds)
    class_label = class_names[class_idx]
    confidence = preds[0][class_idx]
    print(f"Predicted Class: {class_label} with confidence {confidence:.2f}")

# Example usage:
image_path = r"D:\projects\project 2\crop-disease-detection\plantVillages\Tomato_Bacterial_spot\1ba1b688-e5b6-4871-8e70-edbf17bef408___GCREC_Bact.Sp 6125.jpg"

predict_image_class(image_path)
# def preprocess_image(img_path, img_size=128):
#     img = cv2.imread(img_path)
#     if img is None:
#         raise FileNotFoundError(f"Image not found or unable to read: {img_path}")
#     img = cv2.resize(img, (img_size, img_size))
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
#     img = img.astype(np.float32) / 255.0
#     img = np.expand_dims(img, axis=0)
#     return img
