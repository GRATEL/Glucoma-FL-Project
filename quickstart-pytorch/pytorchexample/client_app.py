"""Client side: one simulated hospital trains the global model on its own images."""

import os

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.task import build_model, load_hospital_data
from pytorchexample.task import train as train_fn

app = ClientApp()


def apply_dp(model, global_state, clip, noise):
    """Clip this hospital's update and add Gaussian noise (trainable weights only).

    clip  = maximum update size C (0 turns DP off)
    noise = noise multiplier z (noise std = z * C)
    Returns the update size before clipping.
    """
    gen = torch.Generator().manual_seed(int.from_bytes(os.urandom(4), "little"))
    params = dict(model.named_parameters())
    names = [n for n, p in params.items() if p.requires_grad]
    with torch.no_grad():
        deltas = {n: params[n].cpu() - global_state[n] for n in names}
        norm = torch.sqrt(sum((d ** 2).sum() for d in deltas.values())).item()
        if clip > 0:
            scale = min(1.0, clip / (norm + 1e-12))
            for n in names:
                d = deltas[n] * scale
                if noise > 0:
                    d = d + torch.randn(d.shape, generator=gen) * noise * clip
                params[n].copy_((global_state[n] + d).to(params[n].device))
    return norm


@app.train()
def train(msg: Message, context: Context):
    """Train the received global model on this hospital's local images."""
    model = build_model(pretrained=False)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    global_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    partition_id = context.node_config["partition-id"]
    torch.manual_seed(int(context.run_config["seed"]) + partition_id)
    loader = load_hospital_data(
        partition_id,
        context.run_config["project-root"],
        context.run_config["batch-size"],
        balanced=bool(context.run_config["balanced"]),
    )

    train_loss = train_fn(
        model,
        loader,
        context.run_config["local-epochs"],
        msg.content["config"]["lr"],
        msg.content["config"]["proximal-mu"],
        device,
    )

    # Differential privacy: clip the update and add noise before sending it
    update_norm = apply_dp(
        model,
        global_state,
        float(context.run_config["dp-clip"]),
        float(context.run_config["dp-noise"]),
    )

    # Save the update size to a file so it can be read after the run
    from datetime import datetime
    from pathlib import Path

    log_path = Path(context.run_config["project-root"]) / "results" / "update_norms.csv"
    new_file = not log_path.exists()
    with open(log_path, "a") as f:
        if new_file:
            f.write("time,seed,hospital,dp_clip,dp_noise,update_norm\n")
        f.write(
            f"{datetime.now():%Y-%m-%d %H:%M:%S},{context.run_config['seed']},"
            f"{'ABC'[partition_id]},{context.run_config['dp-clip']},"
            f"{context.run_config['dp-noise']},{update_norm}\n"
        )

    model_record = ArrayRecord(model.state_dict())
    metrics = {
        "train_loss": train_loss,
        "update_norm": update_norm,
        "num-examples": len(loader.dataset),
    }
    content = RecordDict({"arrays": model_record, "metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Not used: evaluation happens on the server's held-out test sets."""
    metrics = {"eval_loss": 0.0, "num-examples": 1}
    return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)