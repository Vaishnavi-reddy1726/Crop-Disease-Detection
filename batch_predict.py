import os
import csv
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load trained model
model = load_model('crop_disease_model.h5')

# Class names list (same order as training)
class_names = ['Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_healthy', 'Tomato_Late_blight', 'Tomato_Target_Spot']

# Image size used in model
IMG_SIZE = 128

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Warning: Unable to read {img_path}")
        return None
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)  # add batch dimension
    return img

def batch_predict(folder_path, output_csv='predictions.csv'):
    results = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                img = preprocess_image(img_path)
                if img is None:
                    continue
                preds = model.predict(img)
                class_idx = np.argmax(preds)
                confidence = preds[0][class_idx]
                class_label = class_names[class_idx]
                results.append([img_path, class_label, confidence])
                print(f"Predicted {img_path} as {class_label} ({confidence:.2f})")

    # Save results to CSV
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Image_Path', 'Predicted_Class', 'Confidence'])
        writer.writerows(results)
    print(f"\nBatch predictions saved to {output_csv}")

# Example usage:
dataset_folder = './plantVillages'   # Change this to your dataset folder path
batch_predict(dataset_folder)
#this code is for doing test for all images at onc