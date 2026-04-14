import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Les 6 catégories
CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

def get_data_tf(data_dir='data', batch_size=32, img_size=(64, 64)):
    """
    Charge les images avec TensorFlow.
    TensorFlow a ses propres outils pour charger les images,
    différents de PyTorch mais le résultat est le même.
    """

    # Charge les images d'entraînement
    train_dataset = keras.utils.image_dataset_from_directory(
        directory=os.path.join(data_dir, 'seg_train'),
        image_size=img_size,       # Redimensionne en 64x64
        batch_size=batch_size,     # Lots de 32 images
        shuffle=True,              # Mélange les images
        label_mode='int'           # Les étiquettes sont des entiers (0,1,2,3,4,5)
    )

    # Charge les images de test
    test_dataset = keras.utils.image_dataset_from_directory(
        directory=os.path.join(data_dir, 'seg_test'),
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False,
        label_mode='int'
    )

    # Normalise les pixels de [0, 255] vers [0, 1]
    # C'est équivalent au transforms.Normalize de PyTorch
    normalization_layer = layers.Rescaling(1.0 / 255)

    train_dataset = train_dataset.map(lambda x, y: (normalization_layer(x), y))
    test_dataset  = test_dataset.map(lambda x, y:  (normalization_layer(x), y))

    # Optimisation de performance : précharge les données en mémoire
    train_dataset = train_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    test_dataset  = test_dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_dataset, test_dataset


def build_model(num_classes=6):
    """
    Construit le CNN avec TensorFlow/Keras.
    La structure est similaire à CNN1 de PyTorch,
    mais la syntaxe est différente et plus compacte.
    """

    model = keras.Sequential([

        # ===== EXTRACTION DE FEATURES =====

        # Bloc 1 : détecte les contours simples
        layers.Conv2D(32, (3, 3), padding='same', activation='relu',
                      input_shape=(64, 64, 3)),  # 64x64 pixels, 3 canaux RGB
        layers.MaxPooling2D(2, 2),               # 64x64 → 32x32

        # Bloc 2 : détecte des formes plus complexes
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),               # 32x32 → 16x16

        # Bloc 3 : détecte des objets entiers
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D(2, 2),               # 16x16 → 8x8

        # ===== CLASSIFICATION =====
        layers.Flatten(),                        # Aplatit en liste 1D
        layers.Dense(256, activation='relu'),    # 256 neurones
        layers.Dropout(0.5),                     # Évite le surapprentissage
        layers.Dense(num_classes, activation='softmax')  # 6 scores → probabilités
    ])

    # Compile le modèle : définit l'optimiseur, la loss et la métrique
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',  # Équivalent de CrossEntropyLoss
        metrics=['accuracy']
    )

    return model


def train_tf(epochs=10, data_dir='data'):
    """
    Entraîne le modèle TensorFlow et le sauvegarde.
    """
    print("Chargement des données TensorFlow...")
    train_ds, test_ds = get_data_tf(data_dir=data_dir)

    print("Construction du modèle...")
    model = build_model()
    model.summary()  # Affiche un résumé de l'architecture

    # Utilise le GPU si disponible
    print(f"GPU disponible : {len(tf.config.list_physical_devices('GPU')) > 0}")

    print("Démarrage de l'entraînement TensorFlow...")
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=test_ds,   # Évalue sur les données de test à chaque époque
        verbose=1                  # Affiche la progression
    )

    # Sauvegarde le modèle au format Keras
    model.save('Fatoumata_BAH_model.keras')
    print("Modèle TensorFlow sauvegardé : Fatoumata_BAH_model.keras")

    return history


def evaluate_tf(data_dir='data'):
    """
    Charge le modèle sauvegardé et l'évalue.
    """
    print("Chargement du modèle TensorFlow...")
    model = keras.models.load_model('Fatoumata_BAH_model.keras')

    _, test_ds = get_data_tf(data_dir=data_dir)

    loss, accuracy = model.evaluate(test_ds)
    print(f"Test Accuracy : {accuracy*100:.2f}% | Test Loss : {loss:.4f}")

if __name__ == '__main__':
    train_tf(epochs=10, data_dir='data')