
import torch

def grpo_length_normalization_audit(
    token_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
) -> dict:

    masked_log_probs = token_log_probs.masked_fill(
        ~token_mask, 0
    )

    token_counts = token_mask.sum(dim=1)

    sequence_summed = (
        masked_log_probs.sum(dim=1) * advantages
    )

    token_averaged = (
        sequence_summed / token_counts.clamp(min=1)
    )

    numerator = sequence_summed.abs().sum()
    denominator = token_averaged.abs().sum()

    safe_denominator = torch.where(
        denominator == 0,
        torch.ones_like(denominator),
        denominator
    )

    magnitude_ratio = torch.where(
        denominator == 0,
        torch.zeros_like(denominator),
        numerator / safe_denominator
    )

    return {
        "sequence_summed": sequence_summed,
        "token_averaged": token_averaged,
        "magnitude_ratio": magnitude_ratio
    }
