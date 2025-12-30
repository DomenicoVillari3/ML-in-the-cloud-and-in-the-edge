import flwr as fl

from fl_server.strategy import get_fedavg_strategy


def main():
    # Parametri FL (coerenti con il vostro setup)
    NUM_ROUNDS = 10
    MIN_FIT_CLIENTS = 2
    MIN_AVAILABLE_CLIENTS = 2
    FRACTION_FIT = 1.0

    print("[Server] Avvio Federated Learning Server")
    print(
        f"[Server] Configurazione: "
        f"{NUM_ROUNDS} round, "
        f"{MIN_FIT_CLIENTS} client, "
        f"fraction_fit={FRACTION_FIT}"
    )

    strategy = get_fedavg_strategy(
        num_rounds=NUM_ROUNDS,
        min_fit_clients=MIN_FIT_CLIENTS,
        min_available_clients=MIN_AVAILABLE_CLIENTS,
        fraction_fit=FRACTION_FIT,
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
