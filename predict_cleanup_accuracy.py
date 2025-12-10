import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load the trained model
model = tf.keras.models.load_model("cleanup_accuracy_model.h5")

# Preprocessing function
def preprocess_image(img_path):
    """Preprocess image before prediction"""
    img = image.load_img(img_path, target_size=(224, 224))  # resize to training size
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # normalize pixels
    return img_array

# Class names (based on folder order)
classes = ["Cleaned", "Uncleaned"]

# Folder containing test images
test_folder = "test_images"

# Loop through all test images
for img_name in os.listdir(test_folder):
    img_path = os.path.join(test_folder, img_name)
    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_array = preprocess_image(img_path)
        prediction = model.predict(img_array)
        predicted_class = int(prediction[0][0] > 0.5)
        print(f"{img_name} → {classes[predicted_class]}")
