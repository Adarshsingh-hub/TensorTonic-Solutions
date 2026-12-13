
import torch

def assistant_only_sft_mask(
    input_ids: torch.Tensor,
    role_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    assistant_role: int = 1,
) -> dict:

    # Step 1: Create labels filled with -100
    labels = torch.full_like(input_ids, -100)

    # Step 2: Create a Boolean loss mask filled with False
    loss_mask = torch.zeros_like(attention_mask, dtype=torch.bool)

    # Step 3: Check which positions are valid targets
    loss_mask[:, :-1] = (
        attention_mask[:, :-1]
        & attention_mask[:, 1:]
        & (role_ids[:, 1:] == assistant_role)
    )

    # Step 4: Assign next-token IDs only at valid positions
    labels[:, :-1] = torch.where(
        loss_mask[:, :-1],
        input_ids[:, 1:],
        -100
    )

    return {
        "labels": labels,
        "loss_mask": loss_mask,
    }
