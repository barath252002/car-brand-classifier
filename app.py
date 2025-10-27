from __future__ import division, print_function

import os

import numpy as np

# Flask utils
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

# from gevent.pywsgi import WSGIServer

# Define a flask app
app = Flask(__name__)

# Model saved with Keras model.save()
MODEL_PATH = "model_resnet50.h5"

# Load your trained model
model = load_model(MODEL_PATH)


def model_predict(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))

    # Preprocessing the image
    x = image.img_to_array(img)
    # x = np.true_divide(x, 255)
    # Scaling
    x = x / 255
    x = np.expand_dims(x, axis=0)

    preds = model.predict(x)
    preds = np.argmax(preds, axis=1)
    # the output order is [Audi, Lamborghini, Mercedes]
    # 0 -> Audi, 1 -> Lamborghini, 2 -> Mercedes
    # this depends on the folder structure of the training data
    if preds == 0:
        preds = "The Car is Audi"
    elif preds == 1:
        preds = "The Car is Lamborghini"
    else:
        preds = "The Car Is Mercedes"
    return preds


@app.route("/", methods=["GET"])
def index():
    # Main page
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        # Get the file from post request
        f = request.files["file"]

        # Save the file to ./uploads
        basepath = os.path.dirname(__file__)
        if not os.path.exists(os.path.join(basepath, "uploads")):
            os.makedirs(os.path.join(basepath, "uploads"))
        file_path = os.path.join(basepath, "uploads", secure_filename(f.filename))
        f.save(file_path)

        # Make prediction
        preds = model_predict(file_path, model)
        result = preds
        return result
    return None


if __name__ == "__main__":
    app.run(debug=True)
