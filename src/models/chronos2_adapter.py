import numpy as np
import torch

from chronos import Chronos2Pipeline

from .common import QUANTILES, validate_forecast


class Chronos2Adapter:

    def __init__(
        self,
        model_dir,
        n_threads=14,
    ):

        torch.set_num_threads(n_threads)

        self.pipeline = Chronos2Pipeline.from_pretrained(
            str(model_dir),
            device_map="cpu",
            dtype=torch.float32,
        )

        self.model = self.pipeline.model
        self.model.float().eval()

    def predict(
        self,
        target,
        past_covariates,
        future_covariates,
    ):

        T = target.shape[0]
        K = past_covariates.shape[0]
        H = future_covariates.shape[-1]

        inputs = [
            {
                "target": target,
                "past_covariates": {
                    f"covariate_{k}": past_covariates[k]
                    for k in range(K)
                },
                "future_covariates": {
                    f"covariate_{k}": future_covariates[k]
                    for k in range(K)
                },
            }
        ]

        with torch.inference_mode():

            quantiles, _ = self.pipeline.predict_quantiles(
                inputs=inputs,
                prediction_length=H,
                quantile_levels=QUANTILES,
                context_length=T,
                batch_size=K + 1,
                cross_learning=False,
            )

        forecast = (
            quantiles[0]
            .detach()
            .cpu()
            .numpy()
        )

        assert forecast.shape == (
            1,
            H,
            len(QUANTILES),
        ), forecast.shape

        return validate_forecast(
            forecast[0],
            H,
        )