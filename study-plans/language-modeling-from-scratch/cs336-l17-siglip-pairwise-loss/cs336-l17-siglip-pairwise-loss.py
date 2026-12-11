
import torch
import torch.nn.functional as F

def siglip_pairwise_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    logit_scale: int | float,
    bias: int | float,
) -> dict:

    # Step 1: Normalize image and text embeddings
    image_norm = image_embeddings / torch.linalg.vector_norm(
        image_embeddings, dim=1, keepdim=True
    ).clamp(min=1e-12)

    text_norm = text_embeddings / torch.linalg.vector_norm(
        text_embeddings, dim=1, keepdim=True
    ).clamp(min=1e-12)

    # Step 2: Calculate pairwise cosine similarities
    similarity = image_norm @ text_norm.T

    # Step 3: Calculate logits
    logits = logit_scale * similarity + bias

    # Step 4: Create pair labels
    B = image_embeddings.shape[0]

    pair_labels = -torch.ones_like(logits)
    pair_labels.fill_diagonal_(1.0)

    # Step 5: Calculate stable pairwise logistic loss
    loss = F.softplus(-pair_labels * logits).mean()

    return {
        "loss": loss,
        "logits": logits,
        "pair_labels": pair_labels,
    }
