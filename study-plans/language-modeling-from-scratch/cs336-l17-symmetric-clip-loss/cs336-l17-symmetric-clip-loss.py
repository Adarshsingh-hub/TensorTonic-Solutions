
import torch
import torch.nn.functional as F

def symmetric_clip_loss(
    image_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    temperature: int | float,
) -> dict:
    image_norm = image_embeddings / torch.linalg.vector_norm(
        image_embeddings, dim=1, keepdim=True
    ).clamp(min=1e-12)
    text_norm = text_embeddings / torch.linalg.vector_norm(
        text_embeddings, dim=1, keepdim=True
    ).clamp(min=1e-12)
    similarities = (image_norm @ text_norm.T) / temperature

    B = image_embeddings.shape[0]
    targets = torch.arange(B, device=image_embeddings.device)
    image_to_text_loss = F.cross_entropy(
        similarities, targets
    )
    text_to_image_loss = F.cross_entropy(
        similarities.T, targets
    )
    loss = (image_to_text_loss + text_to_image_loss) / 2
    image_to_text_accuracy = (
        similarities.argmax(dim=1) == targets
    ).to(image_embeddings.dtype).mean()

    text_to_image_accuracy = (
        similarities.argmax(dim=0) == targets
    ).to(image_embeddings.dtype).mean()

    return {
        "loss": loss,
        "similarities": similarities,
        "image_to_text_accuracy": image_to_text_accuracy,
        "text_to_image_accuracy": text_to_image_accuracy,
    }
