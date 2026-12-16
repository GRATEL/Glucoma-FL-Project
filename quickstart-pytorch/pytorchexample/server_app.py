"""Server side: run FedAvg or FedProx and test the global model after every round."""

import csv
from pathlib import Path

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from pytorchexample.task import build_model, load_test_sets, predict_probs, summarize

app = ServerApp()


def make_evaluate_fn(project_root: str, csv_path: Path):
    refuge_loader, rimone_loader = load_test_sets(project_root)

    def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        model = build_model(pretrained=False)
        model.load_state_dict(arrays.to_torch_state_dict())
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        y, p = predict_probs(model, refuge_loader, device)
        refuge_auc, refuge_se90 = summarize(y, p)
        y, p = predict_probs(model, rimone_loader, device)
        rimone_auc, rimone_se90 = summarize(y, p)

        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(
                    ["round", "refuge_auc", "refuge_se90", "rimone_auc", "rimone_se90"]
                )
            writer.writerow(
                [server_round, refuge_auc, refuge_se90, rimone_auc, rimone_se90]
            )

        return MetricRecord(
            {
                "refuge_auc": refuge_auc,
                "refuge_se90": refuge_se90,
                "rimone_auc": rimone_auc,
                "rimone_se90": rimone_se90,
            }
        )

    return evaluate_fn


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    num_rounds = cfg["num-server-rounds"]
    lr = cfg["learning-rate"]
    mu = float(cfg["proximal-mu"])
    project_root = cfg["project-root"]
    seed = int(cfg["seed"])

    balanced = bool(cfg["balanced"])
    dp_clip = float(cfg["dp-clip"])
    dp_noise = float(cfg["dp-noise"])
    run_name = ("fedavg" if mu == 0 else f"fedprox_mu{mu}") + ("_balanced" if balanced else "")
    if dp_clip > 0:
        run_name += f"_dp_c{dp_clip}_z{dp_noise}"
    run_name += f"_seed{seed}"
    results_dir = Path(project_root) / "results"
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / f"fl_{run_name}.csv"
    if csv_path.exists():
        csv_path.unlink()  # start every run with a fresh results file

    torch.manual_seed(seed)
    global_model = build_model(pretrained=True)
    arrays = ArrayRecord(global_model.state_dict())

    # Evaluation happens on the server, so no client-side evaluation rounds
    strategy = FedAvg(fraction_evaluate=0.0)

    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=ConfigRecord({"lr": lr, "proximal-mu": mu}),
        num_rounds=num_rounds,
        evaluate_fn=make_evaluate_fn(project_root, csv_path),
    )

    model_path = Path(project_root) / "models" / f"fl_{run_name}.pt"
    torch.save(result.arrays.to_torch_state_dict(), model_path)
    print(f"\nSaved final global model to {model_path}")
    print(f"Per-round results saved to {csv_path}")