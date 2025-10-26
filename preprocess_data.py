import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

dataset_path = "./plantVillages"
img_size = 128

images = []
labels = []

class_names = os.listdir(dataset_path)
print("Classes found:", class_names)

for label, class_name in enumerate(class_names):
    class_folder = os.path.join(dataset_path, class_name)
    for img_file in os.listdir(class_folder):
        img_path = os.path.join(class_folder, img_file)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img.astype(np.float32) / 255.0
            images.append(img)
            labels.append(label)

images = np.array(images, dtype=np.float32)
labels = np.array(labels)

x_train, x_test, y_train, y_test = train_test_split(
    images, labels, test_size=0.2, random_state=42
)

# Save arrays to disk
np.save('x_train.npy', x_train)
np.save('x_test.npy', x_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

print(f"Training samples: {len(x_train)}")
print(f"Testing samples: {len(x_test)}")
print("Preprocessed data saved as .npy files.")
