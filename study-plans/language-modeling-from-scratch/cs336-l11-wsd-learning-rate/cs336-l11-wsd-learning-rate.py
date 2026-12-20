
import torch

def wsd_learning_rate(
    total_steps: int,
    warmup_steps: int,
    stable_steps: int,
    peak_learning_rate: int | float,
    final_ratio: int | float,
) -> torch.Tensor:

    # Calculate decay length
    d = total_steps - warmup_steps - stable_steps

    # Phase 1: Linear warmup
    warmup = torch.arange(
        1, warmup_steps + 1,
        dtype=torch.float64,
        device="cpu"
    ) / max(warmup_steps, 1)

    warmup = warmup * peak_learning_rate

    # Phase 2: Stable learning rate
    stable = torch.full(
        (stable_steps,),
        peak_learning_rate,
        dtype=torch.float64,
        device="cpu"
    )

    # Phase 3: Normalized decay progress
    if d == 1:
        progress = torch.ones(
            1, dtype=torch.float64, device="cpu"
        )
    else:
        progress = torch.linspace(
            0, 1, d,
            dtype=torch.float64,
            device="cpu"
        )

    # Cosine decay
    decay = peak_learning_rate * (
        final_ratio
        + (1 - final_ratio)
        * (1 + torch.cos(torch.pi * progress)) / 2
    )

    # Combine all phases
    return torch.cat((warmup, stable, decay))
