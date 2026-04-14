import os
import torch
import numpy as np
import tensorflow as tf
from tensorflow import keras
from flask import Flask, request, jsonify, render_template
from PIL import Image
import torchvision.transforms as transforms

# Import du modèle PyTorch
from models.cnn import CNN1

app = Flask(__name__)

# Les 6 catégories dans l'ordre exact du dataset
CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# ── Chargement des modèles au démarrage du serveur ────────────────────────────

# Modèle PyTorch
device = torch.device('cpu')
pytorch_model = CNN1(num_classes=6).to(device)
pytorch_model.load_state_dict(
    torch.load('Fatoumata_BAH_model.pth', map_location=device)
)
pytorch_model.eval()  # Mode évaluation (désactive le dropout)
print("Modèle PyTorch chargé !")

# Modèle TensorFlow
tf_model = keras.models.load_model('Fatoumata_BAH_model.keras')
print("Modèle TensorFlow chargé !")

# ── Transformation pour PyTorch ───────────────────────────────────────────────
pytorch_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ── Routes Flask ──────────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Page principale — affiche le formulaire HTML"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Reçoit une image uploadée et un choix de modèle,
    retourne la prédiction en JSON.
    """
    # Vérifie qu'une image a bien été envoyée
    if 'image' not in request.files:
        return jsonify({'error': 'Aucune image reçue'}), 400

    file        = request.files['image']
    model_choice = request.form.get('model', 'pytorch')

    # Ouvre l'image avec Pillow et la convertit en RGB
    img = Image.open(file.stream).convert('RGB')

    if model_choice == 'pytorch':
        # Préparation pour PyTorch
        tensor = pytorch_transform(img).unsqueeze(0).to(device)
        # unsqueeze(0) ajoute une dimension : [3,64,64] → [1,3,64,64]
        # car le modèle attend un batch, même d'une seule image

        with torch.no_grad():
            outputs     = pytorch_model(tensor)
            probs       = torch.softmax(outputs, dim=1)[0]
            pred_idx    = probs.argmax().item()
            confidence  = probs[pred_idx].item() * 100

    else:
        # Préparation pour TensorFlow
        img_resized = img.resize((64, 64))
        img_array   = np.array(img_resized) / 255.0      # Normalise [0,255] → [0,1]
        img_array   = np.expand_dims(img_array, axis=0)  # [64,64,3] → [1,64,64,3]

        predictions = tf_model.predict(img_array, verbose=0)
        pred_idx    = np.argmax(predictions[0])
        confidence  = float(np.max(predictions[0])) * 100

    return jsonify({
        'class':      CLASSES[pred_idx],
        'confidence': round(confidence, 2),
        'model':      model_choice
    })


if __name__ == '__main__':
    app.run(debug=True)