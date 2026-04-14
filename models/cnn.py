import torch
import torch.nn as nn

class CNN1(nn.Module):
    """
    Notre réseau de neurones convolutif (CNN) avec PyTorch.
    Il prend une image 64x64 en entrée et prédit une des 6 catégories.
    """

    def __init__(self, num_classes=6):
        super(CNN1, self).__init__()

        # ===== PARTIE 1 : EXTRACTION DE FEATURES =====
        # Le réseau va apprendre à détecter des formes dans les images

        # --- Bloc 1 : détecte les contours simples ---
        self.conv1 = nn.Conv2d(
            in_channels=3,   # 3 canaux : Rouge, Vert, Bleu (image couleur)
            out_channels=32, # 32 filtres différents à apprendre
            kernel_size=3,   # Filtre de taille 3x3 pixels
            padding=1        # Garde la même taille d'image
        )
        self.relu1 = nn.ReLU()         # Activation : garde seulement les valeurs positives
        self.pool1 = nn.MaxPool2d(2)   # Réduit l'image de moitié (64x64 → 32x32)

        # --- Bloc 2 : détecte des formes plus complexes ---
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)   # 32x32 → 16x16

        # --- Bloc 3 : détecte des objets entiers ---
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2)   # 16x16 → 8x8

        # ===== PARTIE 2 : CLASSIFICATION =====
        # Transforme les features en prédiction finale

        self.flatten = nn.Flatten()    # Aplatit le tableau 3D en liste 1D

        self.fc1  = nn.Linear(128 * 8 * 8, 256)  # Couche fully connected
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5) # Éteint 50% des neurones aléatoirement (évite le surapprentissage)
        self.fc2  = nn.Linear(256, num_classes)   # Couche finale : 6 sorties (une par catégorie)

    def forward(self, x):
        """
        Décrit le chemin que prend une image à travers le réseau.
        x = une image (ou un batch d'images)
        """
        # Extraction de features
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.pool3(self.relu3(self.conv3(x)))

        # Classification
        x = self.flatten(x)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x