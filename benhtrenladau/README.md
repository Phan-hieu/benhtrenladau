# MobileNetV2 Web demo

Simple Flask web app to upload an image and predict using the saved model `models/mobilenetv2_model.h5`.

Quick start (Windows PowerShell):

```powershell
python -m pip install -r "d:\bênh trên lá dâu\requirements.txt"
# then start the app
python "d:\bênh trên lá dâu\app.py"

# Open http://127.0.0.1:5000 in your browser
```

Notes:
- The app expects the Keras model file at `models/mobilenetv2_model.h5`.
- Class names are inferred from `dataset/train/*` folders when available.
