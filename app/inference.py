# What this file does: loads the trained model and processes an uploaded image
# for prediction. It has no Streamlit code so it can be imported and tested
# on its own.
# What it reads: the saved .keras model file from outputs/models/.
# What it writes: nothing.
# Why it exists: separates the prediction logic from the UI code so each part
# can be tested and changed without touching the other.

import numpy as np
import cv2
import tensorflow as tf

import config

# This is the final model chosen on validation results after comparing
# baseline, weighted-CE and focal-loss runs on the held-out test split.
MODEL_RUN_NAME = "weighted_os3"
MODEL_PATH = config.MODELS_DIR / f"{MODEL_RUN_NAME}.keras"

# Friendly display names shown in the UI.
# Our internal class names use underscores; these are cleaner for a user.
DISPLAY_NAMES = {
    "Healthy":               "Healthy",
    "Myopia":                "Myopia (pathological)",
    "Retinitis_Pigmentosa":  "Retinitis Pigmentosa",
}


def load_trained_model():
    # Load the saved Keras model from disk.
    # compile=False means we do not need the original loss or optimizer objects,
    # which keeps loading simple and avoids issues with custom loss functions.
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            f"Copy the trained model (outputs/models/{MODEL_RUN_NAME}.keras) "
            f"from Google Colab or the shared drive into that location."
        )
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    return model


def preprocess_upload(file_bytes):
    # Decode and preprocess an image from raw bytes uploaded by the user.
    # These are exactly the same steps as load_image in image_utils.py so
    # an uploaded image is treated identically to a training or test image.
    # We do NOT call load_image directly because load_image reads from a file
    # path, but here we have bytes from a Streamlit upload widget.

    # Decode the bytes into a numpy array and then into a BGR image.
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr_img is None:
        raise ValueError(
            "Could not decode the uploaded file as an image. "
            "Please upload a valid JPG or PNG fundus photograph."
        )

    # Convert from OpenCV BGR order to standard RGB order.
    rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    # Resize to the fixed input size the model expects.
    resized = cv2.resize(rgb_img, config.IMAGE_SIZE, interpolation=cv2.INTER_AREA)

    # Scale pixel values from [0, 255] integer to [0.0, 1.0] float32.
    scaled = resized.astype(np.float32) / 255.0

    return scaled


def predict_probabilities(model, image_array):
    # Add a batch dimension: model.predict expects (batch, H, W, C) but we
    # have a single image of shape (H, W, C).
    batch = np.expand_dims(image_array, axis=0)   # shape (1, 224, 224, 3)
    probs = model.predict(batch, verbose=0)        # shape (1, 3)
    # Return the three probabilities for [Healthy, Myopia, Retinitis_Pigmentosa].
    return probs[0]
