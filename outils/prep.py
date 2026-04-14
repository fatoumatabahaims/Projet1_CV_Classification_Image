import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Les 6 catégories du dataset Intel
CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

def get_data(data_dir='data', batch_size=32):
    """
    Cette fonction charge les images depuis les dossiers
    seg_train et seg_test, les prépare pour le réseau de neurones
    et les retourne sous forme de DataLoader (chargeur de données).
    """

    # --- TRANSFORMATIONS pour l'entraînement ---
    # On modifie légèrement les images pour que le modèle apprenne mieux
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),        # Redimensionne toutes les images en 64x64 pixels
        transforms.RandomHorizontalFlip(),  # Retourne aléatoirement l'image (gauche/droite)
        transforms.RandomRotation(10),      # Rotation aléatoire de ±10 degrés
        transforms.ToTensor(),              # Convertit l'image en tableau de nombres (0 à 1)
        transforms.Normalize(               # Normalise les valeurs pour faciliter l'apprentissage
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --- TRANSFORMATIONS pour les tests ---
    # Pour les tests, on ne modifie pas les images, juste on redimensionne
    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # --- CHARGEMENT des images depuis les dossiers ---
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'seg_train'),  # Chemin vers seg_train
        transform=train_transform
    )

    test_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'seg_test'),   # Chemin vers seg_test
        transform=test_transform
    )

    # --- DATALOADERS ---
    # Charge les images par lots (batch) de 32 pour ne pas surcharger la RAM
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)

    print(f"Images d'entraînement : {len(train_dataset)}")
    print(f"Images de test        : {len(test_dataset)}")
    print(f"Catégories détectées  : {train_dataset.classes}")

    return train_loader, test_loader