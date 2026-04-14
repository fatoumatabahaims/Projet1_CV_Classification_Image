import torch
import torch.nn as nn
import torch.optim as optim

class Trainer:
    """
    Cette classe s'occupe d'entraîner et d'évaluer le modèle CNN.
    """

    def __init__(self, model, device, lr=0.001, weight_decay=1e-4):
        """
        model       : le réseau CNN1 qu'on veut entraîner
        device      : 'cuda' (GPU) ou 'cpu'
        lr          : learning rate (vitesse d'apprentissage)
        weight_decay: régularisation pour éviter le surapprentissage
        """
        self.model  = model
        self.device = device

        # La loss function mesure à quel point le modèle se trompe
        self.criterion = nn.CrossEntropyLoss()

        # L'optimiseur ajuste les poids pour réduire l'erreur
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

    def train_one_epoch(self, train_loader):
        """
        Entraîne le modèle sur TOUTES les images une seule fois.
        Retourne la perte (loss) et la précision (accuracy) moyennes.
        """
        self.model.train()  # Met le modèle en mode entraînement
        total_loss     = 0
        total_correct  = 0
        total_samples  = 0

        for images, labels in train_loader:
            # Envoie les données vers GPU ou CPU
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 1. Remet les gradients à zéro
            self.optimizer.zero_grad()

            # 2. Passe les images dans le réseau → obtient des prédictions
            outputs = self.model(images)

            # 3. Calcule l'erreur entre prédictions et vraies étiquettes
            loss = self.criterion(outputs, labels)

            # 4. Calcule les gradients (backpropagation)
            loss.backward()

            # 5. Met à jour les poids du réseau
            self.optimizer.step()

            # Statistiques
            total_loss    += loss.item() * images.size(0)
            predicted      = outputs.argmax(dim=1)
            total_correct += (predicted == labels).sum().item()
            total_samples += images.size(0)

        avg_loss = total_loss    / total_samples
        accuracy = total_correct / total_samples
        return avg_loss, accuracy

    def evaluate(self, test_loader):
        """
        Évalue le modèle sur les images de test SANS modifier les poids.
        """
        self.model.eval()  # Mode évaluation (désactive le dropout)
        total_loss    = 0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():  # Pas besoin de calculer les gradients ici
            for images, labels in test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs   = self.model(images)
                loss      = self.criterion(outputs, labels)

                total_loss    += loss.item() * images.size(0)
                predicted      = outputs.argmax(dim=1)
                total_correct += (predicted == labels).sum().item()
                total_samples += images.size(0)

        avg_loss = total_loss    / total_samples
        accuracy = total_correct / total_samples
        return avg_loss, accuracy

    def train(self, train_loader, test_loader, epochs=10):
        """
        Boucle d'entraînement complète sur plusieurs époques.
        Une époque = le modèle voit toutes les images une fois.
        """
        print(f"Entraînement sur : {self.device}")
        print("-" * 50)

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.train_one_epoch(train_loader)
            test_loss,  test_acc  = self.evaluate(test_loader)

            print(
                f"Époque {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
                f"Test Loss: {test_loss:.4f}  | Test Acc: {test_acc*100:.2f}%"
            )

        print("-" * 50)
        print("Entraînement terminé !")