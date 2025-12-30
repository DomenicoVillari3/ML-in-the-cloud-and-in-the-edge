import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from PIl import Image

def load_data(partition_id: int, batch_size: int = 32):
    """Carica la partizione di CIFAR-10 per il client specifico."""
    transform = transforms.Compose([
        transforms.ToTensor(), # Converte immagini PIL in tensori
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normalizzazione tra [-1,1]
    ])

    # Carichiamo il dataset (Docker monterà la cartella /data)
    train_data = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_data = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    # Carichiamo gli indici della partizione (generati precedentemente)
    # Se non hai ancora i file .pt, questa funzione va adattata
    indices = torch.load(f"./data/partitions/client_{partition_id}_indices.pt")
    
    train_loader = DataLoader(Subset(train_data, indices), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size) # Il test set può essere comune o locale

    return train_loader, test_loader