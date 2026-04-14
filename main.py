import torch
import argparse
import sys
import os

# Ajoute le dossier outils au chemin Python
sys.path.append(os.path.join(os.path.dirname(__file__), 'outils'))

from outils.prep import get_data
from models.cnn import CNN1
from models.train import Trainer

def parse_args():
    parser = argparse.ArgumentParser(description="Entraînement d'un modèle CNN - Intel Dataset")

    parser.add_argument('--mode',        type=str,   default='train',
                        help="Mode : 'train' ou 'eval'")
    parser.add_argument('--epochs',      type=int,   default=10,
                        help="Nombre d'époques d'entraînement")
    parser.add_argument('--lr',          type=float, default=0.001,
                        help="Learning rate")
    parser.add_argument('--weight_decay',type=float, default=1e-4,
                        help="Weight decay")
    parser.add_argument('--batch_size',  type=int,   default=32,
                        help="Taille des batches")
    parser.add_argument('--cuda',        action='store_true',
                        help="Utiliser le GPU si disponible")

    return parser.parse_args()


def main():
    args = parse_args()

    # --- Choix du device : GPU ou CPU ---
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print(f"Device utilisé : {device}")

    # --- Chargement des données ---
    train_loader, test_loader = get_data(batch_size=args.batch_size)

    # --- Création du modèle ---
    model = CNN1(num_classes=6).to(device)

    # --- Création du Trainer ---
    trainer = Trainer(
        model=model,
        device=device,
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    if args.mode == 'train':
        # === MODE ENTRAÎNEMENT ===
        trainer.train(train_loader, test_loader, epochs=args.epochs)

        # Sauvegarde le modèle entraîné
        torch.save(model.state_dict(), 'Fatoumata_BAH_model.pth')
        print("Modèle sauvegardé : Fatoumata_BAH_model.pth")

    elif args.mode == 'eval':
        # === MODE ÉVALUATION ===
        model.load_state_dict(torch.load('Fatoumata_BAH_model.pth'))
        test_loss, test_acc = trainer.evaluate(test_loader)
        print(f"Test Accuracy : {test_acc*100:.2f}% | Test Loss : {test_loss:.4f}")

    else:
        print(f"Mode inconnu : {args.mode}. Utilise 'train' ou 'eval'.")


if __name__ == '__main__':
    main()