import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from fl_client.model import get_model
from fl_client.train import test


def get_test_loader(batch_size: int = 64):
    """
    Carica il test set globale CIFAR-10.
    Usato SOLO dal server.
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

    test_dataset = datasets.CIFAR10(
        root="/app/data",
        train=False,
        download=False,
        transform=transform,
    )

    return DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )


def evaluate_model(
    model_state_dict=None,
    device: str = "cpu",
    batch_size: int = 64,
):
    """
    Valuta il modello sul test set globale.

    Se model_state_dict è fornito:
    - carica i pesi nel modello (tipico in FL)
    Altrimenti:
    - usa il modello inizializzato random (debug / sanity check)
    """

    device = torch.device(device)

    model = get_model()
    if model_state_dict is not None:
        model.load_state_dict(model_state_dict)

    model.to(device)

    test_loader = get_test_loader(batch_size=batch_size)

    loss, accuracy, f1, num_examples = test(
        model=model,
        testloader=test_loader,
        device=device,
    )

    metrics = {
        "loss": loss,
        "accuracy": accuracy,
        "f1_macro": f1,
        "num_examples": num_examples,
    }

    return loss, metrics
