import os
import gdown
import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image

# Google Drive file ID
file_id = "1SN_s-k-cRLyNZ0CrZsn-ztGUByCrkATT"

model_path = "plant_model.h5"

# Download model if it doesn't exist
if not os.path.exists(model_path):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, model_path, quiet=False)

# Load model
model = tf.keras.models.load_model(model_path)

classes = [
    "Apple_scab",
    "Black_rot",
    "Cedar_apple_rust",
    "Healthy",
    "Powdery_mildew",
    "Leaf_spot"
]

def predict(image):
    img = image.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    return classes[np.argmax(prediction)]

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="label",
    title="Plant Disease Detection"
)

interface.launch(server_name="0.0.0.0", server_port=5000)