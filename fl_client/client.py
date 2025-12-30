import os
from typing import Dict, Tuple

import flwr as fl
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from fl_client.model import get_model
from fl_client.train import train, test


# ---------------------------
# Utility per caricare i dati locali del client
# ---------------------------
def load_client_data(client_id: int, batch_size: int = 32):
    """
    Carica il dataset locale del client usando gli indici precomputati.
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2023, 0.1994, 0.2010),
            ),
        ]
    )

    # Dataset CIFAR-10 completo (train)
    train_dataset = datasets.CIFAR10(
        root="/app/data",
        train=True,
        download=False,
        transform=transform,
    )

    # Carica gli indici locali del client
    indices_path = f"/app/data/partitions/client_{client_id}/client_{client_id}_indices.pt"
    if not os.path.exists(indices_path):
        raise FileNotFoundError(f"Indici non trovati: {indices_path}")

    indices = torch.load(indices_path)

    client_subset = Subset(train_dataset, indices)

    trainloader = DataLoader(
        client_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
    )

    # Test loader locale (opzionale, per evaluate client-side)
    test_dataset = datasets.CIFAR10(
        root="/app/data",
        train=False,
        download=False,
        transform=transform,
    )

    testloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
    )

    return trainloader, testloader, len(client_subset)


# ---------------------------
# Flower Client
# ---------------------------
class FlowerClient(fl.client.NumPyClient):
    def __init__(
        self,
        model,
        trainloader,
        testloader,
        device,
        num_examples,
        local_epochs: int = 1,
    ):
        self.model = model
        self.trainloader = trainloader
        self.testloader = testloader
        self.device = device
        self.num_examples = num_examples
        self.local_epochs = local_epochs

    def get_parameters(self, config: Dict[str, str]):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = {
            k: torch.tensor(v)
            for k, v in zip(self.model.state_dict().keys(), parameters)
        }
        self.model.load_state_dict(state_dict, strict=True)

    def fit(
        self,
        parameters,
        config: Dict[str, str],
    ) -> Tuple[list, int, Dict]:
        print("[Client] Inizio training locale")

        self.set_parameters(parameters)

        metrics = train(
            model=self.model,
            trainloader=self.trainloader,
            epochs=self.local_epochs,
            device=self.device,
        )

        return (
            self.get_parameters({}),
            metrics["num_examples"],
            {
                "loss": metrics["loss"],
                "accuracy": metrics["accuracy"],
            },
        )

    def evaluate(
        self,
        parameters,
        config: Dict[str, str],
    ) -> Tuple[float, int, Dict]:
        print("[Client] Valutazione locale")

        self.set_parameters(parameters)

        loss, accuracy, f1, total = test(
            model=self.model,
            testloader=self.testloader,
            device=self.device,
        )

        return (
            loss,
            total,
            {
                "accuracy": accuracy,
                "f1_macro": f1,
            },
        )


# ---------------------------
# Main
# ---------------------------
def main():
    client_id = int(os.environ.get("CLIENT_ID", "1"))
    server_address = os.environ.get("SERVER_ADDRESS", "fl-server:8080")

    print(f"[Client {client_id}] Avvio")
    print(f"[Client {client_id}] Server: {server_address}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trainloader, testloader, num_examples = load_client_data(client_id)

    model = get_model()

    client = FlowerClient(
        model=model,
        trainloader=trainloader,
        testloader=testloader,
        device=device,
        num_examples=num_examples,
        local_epochs=1,
    )

    fl.client.start_numpy_client(
        server_address=server_address,
        client=client,
    )


if __name__ == "__main__":
    main()
