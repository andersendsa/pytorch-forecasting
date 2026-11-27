M Layer v2
===========

.. warning::
    Please note that the v2 modules are currently in active-development and is in beta right now, so please use this API with caution.
    See complete documentation for v2 API :doc:`here <api_v2>` and stable v1 documentation :doc:`here <api>`.

.. _models:

.. currentmodule:: pytorch_forecasting

The forecasting models in the V2 ecosystem are designed with a strict emphasis on modularity and separation of concerns. The architecture decouples algorithmic logic from data processing, ensuring that models act as pure, data-agnostic PyTorch Lightning instances.

Available Models
----------------

Below is a summary of the forecasting models currently implemented and supported in the new API.

.. model-overview-v2::

LightTS point forecasts
-----------------------

Given a numeric ``TimeSeries`` dataset, train LightTS directly with Lightning.
It uses the target history and any historical continuous covariates. The point
forecast is in the same units as the labels. With multiple targets, its last
axis follows the target order in the datamodule metadata.

.. code-block:: python

    from lightning import Trainer
    from pytorch_forecasting.data.data_module import TslibDataModule
    from pytorch_forecasting.models import LightTS

    dm = TslibDataModule(time_series=dataset, context_length=48, prediction_length=6)
    model = LightTS(metadata=dm.metadata, chunk_size=12)
    trainer = Trainer(max_epochs=3)
    trainer.fit(model, datamodule=dm)
    dm.setup("predict")
    forecast = model.predict(dm.predict_dataloader(), trainer=trainer)["prediction"]

For multi-target evaluation, read labels from the dataloader in target order.
The shared prediction callback's optional ``return_info=["y"]`` expects a
tensor per batch, while ``TslibDataModule`` supplies a list of target tensors.

Implementing new architectures
-------------------------------

Please see the `Extension Templates <https://github.com/sktime/pytorch-forecasting/tree/main/extension_templates/v2>`_ to understand the process and design of the implementations.

Every model should inherit from a base model in :py:mod:`~pytorch_forecasting.models.base._base_model_v2`.

.. autoclass:: pytorch_forecasting.models.base._base_model_v2.BaseModel
   :noindex:
   :members: __init__


API Reference
-------------

See the detailed API documentation for the V2 base classes and specific model implementations below:

.. currentmodule:: pytorch_forecasting

.. autosummary::
   :toctree: api

   models.base._base_model_v2.BaseModel
   models.base._tslib_base_model_v2.TslibBaseModel
   models.temporal_fusion_transformer._tft_v2.TFT
   models.dlinear._dlinear_v2.DLinear
   models.samformer._samformer_v2.Samformer
   models.tide._tide_dsipts._tide_v2.TIDE
   models.timexer._timexer_v2.TimeXer
   models.tsmixer._tsmixer_v2.TSMixer
   models.xlstm._xlstm_v2.xLSTMTime_v2
   models.mlp._decodermlp_v2.DecoderMLP_v2
   models.softs._softs_v2.SOFTS
   models.scinet._scinet_v2.SCINet_v2
   models.patch_tst._patch_tst_v2.PatchTST_v2
   models.frets._frets_v2.FreTS
   models.lightts._lightts_v2.LightTS
   models.modern_tcn._modern_tcn_v2.ModernTCN
   models.units._units_v2.UniTS
   models.nhits._nhits_v2.NHiTS_v2
