
import torch

def min_snr_weighted_loss(
    per_sample_mse: torch.Tensor,
    timesteps: torch.Tensor,
    alpha_bars: torch.Tensor,
    gamma: float,
    prediction_type: str
) -> dict:

    # Step 1: Extract alpha bars
    alpha = alpha_bars[timesteps]

    # Step 2: Calculate SNR
    snr = alpha / (1 - alpha)

    # Step 3: Cap SNR
    capped_snr = snr.clamp(max=gamma)

    # Step 4: Calculate weights
    if prediction_type == "epsilon":
        weights = capped_snr / snr

    elif prediction_type == "x0":
        weights = capped_snr

    elif prediction_type == "v":
        weights = capped_snr / (snr + 1)

    else:
        raise ValueError("Invalid prediction type")

    # Step 5: Weighted mean loss
    loss = (weights * per_sample_mse).mean().item()

    return {
        "snr": snr,
        "weights": weights,
        "loss": loss
    }
