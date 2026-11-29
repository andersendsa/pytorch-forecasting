"""LightTS forecasting from THUML's Time-Series-Library."""

import torch
from torch import nn
from torch.nn import functional as F

from pytorch_forecasting.data import TslibDataModuleMetadata
from pytorch_forecasting.metrics import MAE
from pytorch_forecasting.models.base._tslib_base_model_v2 import TslibBaseModel
from pytorch_forecasting.utils._validation import _check_positive, _check_type


class _MultiTargetMAE(MAE):
    """Align TslibDataModule's list of labels with the forecast's target axis."""

    def update(self, y_pred, target):
        super().update(y_pred, torch.stack(target, dim=-1))

    def to_prediction(self, y_pred):
        return y_pred


class _IEBlock(nn.Module):
    """Project features at each node, then exchange information across nodes."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_nodes):
        super().__init__()
        self.spatial_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim // 4),
        )
        self.channel_proj = nn.Linear(num_nodes, num_nodes)
        nn.init.eye_(self.channel_proj.weight)
        self.output_proj = nn.Linear(hidden_dim // 4, output_dim)

    def forward(self, x):
        features = self.spatial_proj(x.transpose(1, 2)).transpose(1, 2)
        features = features + self.channel_proj(features)
        return self.output_proj(features.transpose(1, 2)).transpose(1, 2)


class LightTS(TslibBaseModel):
    """Forecast numeric targets from their history and past continuous covariates.

    Parameters
    ----------
    metadata : TslibDataModuleMetadata or dict
        Metadata from the configured TslibDataModule.
    d_model : int, default=128
        Hidden width. Each sampling path emits a quarter of this width and
        their concatenation must fit the half-width final block.
    chunk_size : int, default=24
        Maximum sampling chunk size, capped by both context and horizon.
    optimizer : str, default="adam"
        Optimizer used by the Lightning training loop.
    optimizer_params : dict, optional
        Keyword arguments for the optimizer.

    Notes
    -----
    Training minimizes mean absolute error across samples, steps, and targets.
    Point predictions use the same units as the labels. Their shape is
    (batch, horizon) for one target and (batch, horizon, targets) for
    multiple targets, in metadata order.

    For multi-target evaluation, read labels from the dataloader. It supplies
    a list of target tensors in metadata order. The prediction callback's
    optional ``return_info=["y"]`` expects a single tensor per batch.

    References
    ----------
    `THUML forecasting implementation
    <https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/LightTS.py>`_.

    Examples
    --------
    Given a ``TimeSeries`` dataset with numeric targets, fit LightTS and
    collect its point forecasts.

    .. code-block:: python

        from lightning import Trainer
        from pytorch_forecasting.data.data_module import TslibDataModule
        from pytorch_forecasting.models import LightTS

        dm = TslibDataModule(
            time_series=dataset, context_length=48, prediction_length=6
        )
        model = LightTS(metadata=dm.metadata, chunk_size=12)
        trainer = Trainer(max_epochs=3)
        trainer.fit(model, datamodule=dm)
        dm.setup("predict")
        forecast = model.predict(dm.predict_dataloader(), trainer=trainer)["prediction"]
    """

    def __init__(
        self,
        metadata: TslibDataModuleMetadata | dict,
        d_model: int = 128,
        chunk_size: int = 24,
        optimizer: str = "adam",
        optimizer_params: dict | None = None,
    ):
        n_targets = metadata["n_features"]["target"]
        super().__init__(
            metadata=metadata,
            loss=MAE() if n_targets == 1 else _MultiTargetMAE(),
            optimizer=optimizer,
            optimizer_params=optimizer_params,
        )
        # Lightning loggers and checkpoints need serializable metadata.
        self.save_hyperparameters(
            {"metadata": dict(metadata), "d_model": d_model, "chunk_size": chunk_size}
        )
        for name, size in (
            ("context_length", self.context_length),
            ("prediction_length", self.prediction_length),
            ("chunk_size", chunk_size),
            ("n_targets", n_targets),
        ):
            _check_type(size, int, name)
            _check_positive(size, name)
        _check_type(self.cont_dim, int, "n_features.continuous")
        if self.cont_dim < 0:
            raise ValueError("n_features.continuous must be non-negative.")
        _check_type(d_model, int, "d_model")
        branch_width = d_model // 4
        if branch_width < 4 or 2 * branch_width != d_model // 2:
            raise ValueError(
                "d_model must be at least 16 and satisfy "
                "2 * (d_model // 4) == d_model // 2."
            )

        self.chunk_size = min(chunk_size, self.context_length, self.prediction_length)
        self.padding = -self.context_length % self.chunk_size
        padded_length = self.context_length + self.padding
        self.num_chunks = padded_length // self.chunk_size
        self.layer_1 = _IEBlock(
            self.chunk_size, branch_width, branch_width, self.num_chunks
        )
        self.chunk_proj_1 = nn.Linear(self.num_chunks, 1)
        self.layer_2 = _IEBlock(
            self.chunk_size, branch_width, branch_width, self.num_chunks
        )
        self.chunk_proj_2 = nn.Linear(self.num_chunks, 1)
        self.layer_3 = _IEBlock(
            2 * branch_width,
            d_model // 2,
            self.prediction_length,
            n_targets + self.cont_dim,
        )
        self.ar = nn.Linear(padded_length, self.prediction_length)

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return forecasts of shape (batch, horizon, targets) in target units."""
        targets, covariates = x["history_target"], x["history_cont"]
        if targets.ndim != 3 or targets.shape[1:] != (
            self.context_length,
            self.target_dim,
        ):
            raise ValueError(
                "history_target shape must match context_length and target count."
            )
        batch_size = targets.size(0)
        if covariates.shape != (batch_size, self.context_length, self.cont_dim):
            raise ValueError(
                "history_cont shape must match history_target and continuous count."
            )
        history = torch.cat((targets, covariates), dim=-1)
        history = F.pad(history, (0, 0, 0, self.padding))
        n_channels = history.size(-1)
        highway = self.ar(history.transpose(1, 2)).transpose(1, 2)

        # Each column is a chunk of consecutive steps in the first sampling path.
        size, count = self.chunk_size, self.num_chunks
        contiguous = history.reshape(batch_size, count, size, n_channels)
        contiguous = contiguous.permute(0, 3, 2, 1).reshape(-1, size, count)
        contiguous = self.chunk_proj_1(self.layer_1(contiguous)).squeeze(-1)

        # In the interval path, successive steps in each column are count apart.
        interval = history.reshape(batch_size, size, count, n_channels)
        interval = interval.permute(0, 3, 1, 2).reshape(-1, size, count)
        interval = self.chunk_proj_2(self.layer_2(interval)).squeeze(-1)

        features = torch.cat((contiguous, interval), dim=-1)
        features = features.reshape(batch_size, n_channels, -1).transpose(1, 2)
        forecast = self.layer_3(features) + highway
        return {"prediction": forecast[..., : self.target_dim]}
