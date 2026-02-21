import tensorflow as tf         
import numpy as np              
from tensorflow.keras.preprocessing import image  
import os                        

# Load trained model
MODEL_PATH = "model/plant_disease_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Get class names from dataset folder
CLASS_NAMES = sorted(os.listdir("dataset/train"))

# Function to predict if a leaf is healthy or diseased
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))  # resize image
    img_array = np.array(img) / 255.0                       # normalize pixels
    img_array = np.expand_dims(img_array, axis=0)           # add batch dimension

    preds = model.predict(img_array, verbose=0)             # make prediction
    class_index = np.argmax(preds)                          # get predicted class
    confidence = np.max(preds)                              # get confidence score

    return CLASS_NAMES[class_index], confidence             # return result
