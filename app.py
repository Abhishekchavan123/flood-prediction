import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads/'
PREDICT_FOLDER = 'static/predictions/'
MODEL_PATH = 'model/flood_unet_tf1.h5'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICT_FOLDER, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

def predict_and_save_mask(image_path, save_path):
    image = load_img(image_path, target_size=(256, 256))
    input_arr = img_to_array(image) / 255.0
    input_arr = np.expand_dims(input_arr, axis=0)
    pred_mask = model.predict(input_arr)[0, :, :, 0]
    binary_mask = (pred_mask > 0.5).astype(np.uint8) * 255
    cv2.imwrite(save_path, binary_mask)
    return save_path

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['image']
        if file:
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            output_path = os.path.join(PREDICT_FOLDER, 'mask_' + filename)
            predict_and_save_mask(filepath, output_path)
            return render_template('index.html', input_image=filepath, output_image=output_path)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
