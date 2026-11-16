"""Client side: one simulated hospital trains the global model on its own images."""

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from pytorchexample.task import build_model, load_hospital_data
from pytorchexample.task import train as train_fn

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    """Train the received global model on this hospital's local images."""
    model = build_model(pretrained=False)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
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

    model_record = ArrayRecord(model.state_dict())
    metrics = {"train_loss": train_loss, "num-examples": len(loader.dataset)}
    content = RecordDict({"arrays": model_record, "metrics": MetricRecord(metrics)})
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    """Not used: evaluation happens on the server's held-out test sets."""
    metrics = {"eval_loss": 0.0, "num-examples": 1}
    return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)