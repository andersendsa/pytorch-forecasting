"""LightTS point forecasting with the v2 TslibDataModule."""

from lightning import Trainer
import numpy as np
import pandas as pd
import pytest
import torch

from pytorch_forecasting.data import TimeSeries
from pytorch_forecasting.data.data_module import TslibDataModule
from pytorch_forecasting.models import LightTS


def make_datamodule(targets, covariates):
    time = np.arange(23)
    # Column order deliberately differs from the two-target metadata order.
    data = pd.DataFrame(
        {"time": time, "group": 0, "a": -time - 5.0, "z": time + 40.0, "temp": time / 7}
    )
    dataset = TimeSeries(
        data=data[["time", "group", *reversed(targets), *covariates]],
        time="time",
        group=["group"],
        target=targets,
        num=targets + covariates,
        known=covariates,
    )
    return TslibDataModule(
        time_series=dataset,
        context_length=10,
        prediction_length=3,
        batch_size=4,
        shuffle=False,
    )


@pytest.mark.parametrize("targets", [["z"], ["z", "a"]])
@pytest.mark.parametrize("covariates", [[], ["temp"]])
def test_real_batch(targets, covariates):
    dm = make_datamodule(targets, covariates)
    dm.setup("fit")
    x, labels = next(iter(dm.train_dataloader()))
    model = LightTS(metadata=dm.metadata, d_model=32)
    assert dm.metadata.feature_names["target"] == targets
    for layer in (model.layer_1, model.layer_2, model.layer_3):
        weight = layer.channel_proj.weight
        torch.testing.assert_close(weight, torch.eye(weight.size(0)))

    pred = model(x)["prediction"]
    actual = (
        torch.stack(labels, dim=-1)
        if isinstance(labels, list)
        else labels.unsqueeze(-1)
    )
    assert pred.shape == actual.shape == (4, 3, len(targets))
    loss = model.loss(pred, labels)
    torch.testing.assert_close(loss, (pred - actual).abs().mean())
    loss.backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )

    model.eval()
    changed = dict(x)
    for key, value in x.items():
        if key.startswith("future_"):
            changed[key] = ~value if value.dtype == torch.bool else value + 100
    with torch.no_grad():
        torch.testing.assert_close(
            model(changed)["prediction"], model(x)["prediction"], atol=0, rtol=0
        )

        # Pass the last observation through the highway to check units and order.
        for parameter in model.parameters():
            parameter.zero_()
        model.ar.weight[:, dm.context_length - 1] = 1
        expected = x["history_target"][:, -1:, :].expand_as(actual)
        torch.testing.assert_close(model(x)["prediction"], expected)
        torch.testing.assert_close(expected[:, 0, 0], actual[:, 0, 0] - 1)
        if len(targets) > 1:
            torch.testing.assert_close(expected[:, 0, 1], actual[:, 0, 1] + 1)


@pytest.mark.parametrize("targets", [["z"], ["z", "a"]])
def test_lightning_fit_and_predict(targets, tmp_path):
    dm = make_datamodule(targets, ["temp"])
    model = LightTS(metadata=dm.metadata, d_model=16)
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        default_root_dir=tmp_path,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(model, datamodule=dm)
    assert trainer.global_step == 2
    assert torch.isfinite(trainer.callback_metrics["val_loss"])

    dm.setup("predict")
    loader = dm.predict_dataloader()
    pred = model.predict(loader, trainer=trainer)["prediction"]
    with torch.no_grad():
        expected = torch.cat([model(x)["prediction"] for x, _ in loader])
    if len(targets) == 1:
        expected = expected.squeeze(-1)
    assert pred.isfinite().all()
    torch.testing.assert_close(pred, expected)


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        (
            12,
            [
                [-2.33417559, -1.81439400],
                [0.04349607, -0.49552783],
                [0.70294726, 1.11565900],
            ],
        ),
        (
            10,
            [
                [-0.90630543, -0.33732560],
                [-1.46275353, -2.05056047],
                [-0.42572075, -0.04468405],
            ],
        ),
    ],
)
def test_thuml_forecast(context, expected):
    # Frozen outputs from models/LightTS.py at THUML commit
    # 4e938a1767106324dd753b2a44832bf870a0252e, with the same weights and input.
    model = LightTS(
        metadata={
            "context_length": context,
            "prediction_length": 3,
            "n_features": {"target": 2, "continuous": 1},
        },
        d_model=32,
        chunk_size=24,
    ).eval()
    assert model.chunk_size == 3
    generator = torch.Generator().manual_seed(241)
    history = torch.arange(context * 3, dtype=torch.float32).reshape(1, context, 3) / 11
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.uniform_(-0.5, 0.5, generator=generator)
        out = model(
            {"history_target": history[..., :2], "history_cont": history[..., 2:]}
        )
    torch.testing.assert_close(
        out["prediction"][0], torch.tensor(expected), atol=1e-6, rtol=0
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("context_length", 0),
        ("prediction_length", 0),
        ("chunk_size", 0),
        ("d_model", 15),
        ("d_model", 18),
    ],
)
def test_invalid_sizes(key, value):
    metadata = {
        "context_length": 12,
        "prediction_length": 3,
        "n_features": {"target": 1, "continuous": 0},
    }
    kwargs = {"chunk_size": 3, "d_model": 16}
    if key in metadata:
        metadata[key] = value
    else:
        kwargs[key] = value
    with pytest.raises(ValueError, match=key):
        LightTS(metadata=metadata, **kwargs)
