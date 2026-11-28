import sys
import json
import numpy as np
import librosa
from keras.models import model_from_json

# Get audio file path
audio_file = sys.argv[1]

# Load model
with open("model.json", "r") as json_file:
    loaded_model_json = json_file.read()

loaded_model = model_from_json(loaded_model_json)
loaded_model.load_weights("saved_models/Emotion_Voice_Detection_Model.h5")

# Original project preprocessing
X, sample_rate = librosa.load(
    audio_file,
    res_type="kaiser_fast",
    duration=2.5,
    sr=22050 * 2,
    offset=0.5
)

sample_rate = np.array(sample_rate)

mfccs = np.mean(
    librosa.feature.mfcc(
        y=X,
        sr=sample_rate,
        n_mfcc=13
    ),
    axis=0
)

features = np.expand_dims(mfccs, axis=0)
features = np.expand_dims(features, axis=2)

# Prediction
prediction = loaded_model.predict(features, verbose=0)

class_index = int(np.argmax(prediction))
confidence = float(prediction[0][class_index])

# Project's class mapping
labels = {
    0: "Female Angry",
    1: "Female Calm",
    2: "Female Fearful",
    3: "Female Happy",
    4: "Female Sad",
    5: "Male Angry",
    6: "Male Calm",
    7: "Male Fearful",
    8: "Male Happy",
    9: "Male Sad"
}

result = {
    "class_index": class_index,
    "label": labels[class_index],
    "confidence": confidence
}

print(json.dumps(result))