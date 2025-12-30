from typing import Dict, Optional, Tuple

import flwr as fl
import torch

from fl_server.evaluate import evaluate_model


def get_fedavg_strategy(
    num_rounds: int = 10,
    min_fit_clients: int = 6,
    min_available_clients: int = 6,
    fraction_fit: float = 1.0,
):
    """
    Restituisce una strategia FedAvg configurata per il progetto.

    Parametri:
    - num_rounds: numero di round FL
    - min_fit_clients: client minimi per il training
    - min_available_clients: client minimi disponibili
    - fraction_fit: frazione di client selezionati a ogni round
    """

    def evaluate_fn(
        server_round: int,
        parameters: fl.common.NDArrays,
        config: Dict[str, str],
    ) -> Optional[Tuple[float, Dict[str, float]]]:
        """
        Funzione di valutazione globale chiamata dal server Flower.
        """

        print(f"[Server] Valutazione globale - Round {server_round}")

        # Convertiamo i parametri Flower (numpy) in state_dict PyTorch
        params_dict = zip(
            [k for k in evaluate_model.__annotations__], parameters
        )

        state_dict = {
            k: torch.tensor(v)
            for k, v in zip(
                evaluate_model.__globals__["get_model"]().state_dict().keys(),
                parameters,
            )
        }

        loss, metrics = evaluate_model(
            model_state_dict=state_dict,
            device="cpu",
        )

        print(
            f"[Server] Round {server_round} | "
            f"Loss: {metrics['loss']:.4f}, "
            f"Accuracy: {metrics['accuracy']:.4f}, "
            f"F1-macro: {metrics['f1_macro']:.4f}"
        )

        return loss, metrics

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_fit_clients,
        min_available_clients=min_available_clients,
        evaluate_fn=evaluate_fn,
    )

    return strategy
