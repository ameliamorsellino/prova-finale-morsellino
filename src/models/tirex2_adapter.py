import numpy as np
import torch

from tirex2 import TimeseriesType, load_model

from .common import QUANTILES, validate_forecast


class TiRex2Adapter:

    def __init__(
        self,
        model_dir,
        n_threads=14,
    ):

        torch.set_num_threads(n_threads)

        self.pipeline = load_model(
            model_dir,
            device="cpu",
            compile=False,
        )

        self.model = self.pipeline.model
        self.model.float().eval()

        self.native_context = int(
            self.model.context_len
        )

        self.native_future = int(
            self.model.future_len
        )

        self.patch_size = int(
            self.model.input_patch_size
        )

        native_quantiles = torch.as_tensor(
            self.model.quantiles
        ).detach().cpu().numpy()

        assert np.allclose(
            native_quantiles,
            QUANTILES,
        )

    def runtime_configuration(self, T, H):

        context = max(
            self.native_context,
            T,
        )

        future = max(
            self.native_future,
            H,
        )

        # Round up to a multiple of patch size
        context = (
            (context + self.patch_size - 1)
            // self.patch_size
            * self.patch_size
        )

        future = (
            (future + self.patch_size - 1)
            // self.patch_size
            * self.patch_size
        )

        mode = (
            "extended"
            if (
                context > self.native_context
                or future > self.native_future
            )
            else "native"
        )

        return context, future, mode

    def predict(
        self,
        target,
        past_covariates,
        future_covariates,
    ):

        T = target.shape[0]
        H = future_covariates.shape[-1]

        context_len, future_len, _ = (
            self.runtime_configuration(T, H)
        )

        context = torch.from_numpy(
            target
        ).reshape(1, T)

        covariates = torch.from_numpy(
            np.concatenate(
                [
                    past_covariates,
                    future_covariates,
                ],
                axis=-1,
            )
        )

        ts = TimeseriesType(
            target=context,
            past_covariates=None,
            future_covariates=covariates,
        )

        try:

            self.model.context_len = context_len

            self.model.future_len = future_len

            with torch.inference_mode():

                forecast = self.pipeline.forecast(
                    [ts],
                    prediction_length=H,
                    output_type="numpy",
                    batch_size=1,
                )[0]

        finally:

            # Restore original configuration
            self.model.context_len = (
                self.native_context
            )

            self.model.future_len = (
                self.native_future
            )

        assert forecast.shape == (
            1,
            len(QUANTILES),
            H,
        ), forecast.shape

        # (1, Q, H) -> (H, Q)
        forecast = forecast[0].T

        return validate_forecast(
            forecast,
            H,
        )