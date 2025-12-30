import torch
from torchvision import datasets
import numpy as np
import os

def create_partitions_dirichlet(num_clients=6, alpha=0.42):
    """
    Partiziona CIFAR-10 usando la distribuzione di Dirichlet.
    alpha -> 0: Molto Non-IID (squilibrato)
    alpha -> inf: IID (equilibrato)
    """

    # 1. Carico etichette dataset
    trainset = datasets.CIFAR10(root="./data", train=True, download=True)
    print("Dataset CIFAR-10 caricato per la partizione.")

    num_classes = 10
    np.random.seed(42)
    labels = np.array(trainset.targets)
    print(f"Totale campioni nel dataset di training: {len(labels)}")
    
    partition_dir = "./data/partitions"
    os.makedirs(partition_dir, exist_ok=True)

    for i in range(num_clients):
        os.makedirs(os.path.join(partition_dir, f"client_{i+1}"), exist_ok=True)
    
    # Inizializzo la lista di indici per ogni client
    client_idcs = [[] for _ in range(num_clients)]
    
    # 2. Distribuzione dei campioni per ogni classe
    for k in range(num_classes):
        # Prendiamo tutti gli indici della classe k
        idx_k = np.where(labels == k)[0]
        np.random.shuffle(idx_k)
        
        # Generiamo le proporzioni Dirichlet per questa classe k tra i client
        proportions = np.random.dirichlet([alpha] * num_clients)
        print(f"Classe {k}: proporzioni Dirichlet per i client: {proportions}")

        # Trasformiamo le proporzioni in punti di split per l'array
        # np.cumsum crea una scala da 0 a 1, moltiplicata per il numero di campioni
        split_points = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
        
        # Dividiamo gli indici della classe k in base ai punti di split
        idx_batch = np.split(idx_k, split_points)
        
        # Assegniamo ogni pezzetto al client corrispondente
        for j in range(num_clients):
            client_idcs[j].extend(idx_batch[j])

    # 3. Salvataggio degli indici (Corretto il nome della variabile da 'partitions' a 'client_idcs')
    for i in range(num_clients):
        # Convertiamo la lista di indici in un tensore PyTorch prima di salvare
        current_client_indices = torch.tensor(client_idcs[i])
        
        partition_path = os.path.join(partition_dir,f"client_{i+1}", f"client_{i+1}_indices.pt")
        torch.save(current_client_indices, partition_path)
        
        print(f"Client {i+1}: salvati {len(current_client_indices)} campioni (Alpha: {alpha})")

if __name__ == "__main__":
    create_partitions_dirichlet(num_clients=6, alpha=0.5)
