import numpy as np
import torch

from t0 import T0Forecaster

from .common import (
    QUANTILES,
    validate_forecast,
)


class T0Adapter:

    def __init__(
        self,
        model_dir,
        n_threads=14,
    ):

        torch.set_num_threads(n_threads)

        self.model = (
            T0Forecaster.from_pretrained(
                str(model_dir)
            )
            .to("cpu")
            .float()
            .eval()
        )

    def predict(
        self,
        target,
        past_covariates,
        future_covariates,
    ):

        T = target.shape[0]
        H = future_covariates.shape[-1]

        context = torch.from_numpy(
            target
        ).reshape(1, T)

        covariates = np.concatenate(
            [
                past_covariates,
                future_covariates,
            ],
            axis=-1,
        )

        covariates = torch.from_numpy(
            covariates
        ).unsqueeze(0)

        with torch.inference_mode():

            result = self.model.predict(
                context,
                horizon=H,
                quantile_levels=QUANTILES,
                context_length=T,
                future_covariates=covariates,
                trim_leading_missing=False,
                symmetric_averaging=False,
                clip_nonnegative=False,
                snap_integers=False,
                drop_constant_covariates=True,
            )

        forecast = (
            result.quantiles
            .detach()
            .cpu()
            .numpy()
        )

        assert forecast.shape == (
            1, H, 9
        )

        return validate_forecast(
            forecast[0],
            H,
        )