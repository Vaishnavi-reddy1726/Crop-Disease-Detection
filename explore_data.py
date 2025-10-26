
import os
import cv2
import matplotlib.pyplot as plt

# Replace this path with the location of your downloaded dataset inside the project folder
dataset_path = "./PlantVillages"

# List the disease classes (folders)
classes = os.listdir(dataset_path)
print("Classes:", classes)

# Load and display one sample image from the first class
sample_class = classes[0]
sample_img_path = os.path.join(dataset_path, sample_class, os.listdir(os.path.join(dataset_path, sample_class))[0])
image = cv2.imread(sample_img_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image)
plt.title(sample_class)
plt.show()
