import torch

def clipped_grpo_surrogate(
    new_log_probs: torch.Tensor, old_log_probs: torch.Tensor,
    advantages: torch.Tensor, token_mask: torch.Tensor,
    clip_epsilon: int | float = 0.2,
) -> dict:
    dtype = new_log_probs.dtype
    work_dtype = (
        torch.float32
        if dtype in (torch.float16, torch.bfloat16)
        else dtype
    )

    log_ratio = (
        new_log_probs.to(work_dtype) - old_log_probs.to(work_dtype)
    )
    ratio = torch.exp(log_ratio.clamp(-60,60))

    lower = 1- clip_epsilon
    upper = 1+ clip_epsilon

    clipped_ratio = ratio.clamp(lower,upper)

    A = advantages.to(work_dtype).unsqueeze(1)
    original = ratio * A
    clipped = clipped_ratio * A

    surrogate = torch.minimum(original,clipped)

    surrogate = surrogate.masked_fill(~token_mask,0)

    token_counts = token_mask.sum(dim = 1)
    total_tokens = token_counts.sum()

    loss = -surrogate.sum()/total_tokens.clamp(min=1)

    per_sequence_surrogate = (
        surrogate.sum(dim=1)/token_counts.clamp(min=1)
        
    )

    outside = (ratio < lower) | (ratio>upper)
    clipped_count = (outside&token_mask).sum()

    clipped_fraction = (
        clipped_count.to(work_dtype)/total_tokens.clamp(min=1)
    )

    return{
        "loss": loss.to(dtype),
        "per_sequence_surrogate": per_sequence_surrogate.to(dtype),
        "clipped_fraction": clipped_fraction.to(dtype)
    }
    