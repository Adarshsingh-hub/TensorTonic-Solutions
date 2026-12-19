
import torch

def policy_value_training_step(
    features: torch.Tensor,
    policy_weight: torch.Tensor,
    policy_bias: torch.Tensor,
    value_weight: torch.Tensor,
    value_bias: torch.Tensor,
    target_policies: torch.Tensor,
    target_values: torch.Tensor,
    learning_rate: float,
    l2_coefficient: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    
    X = features.detach()
    pi = target_policies.detach()
    z = target_values.detach()

    
    wp = policy_weight.detach().clone().requires_grad_(True)
    bp = policy_bias.detach().clone().requires_grad_(True)
    wv = value_weight.detach().clone().requires_grad_(True)
    bv = value_bias.detach().clone().requires_grad_(True)

   
    logits = X @ wp.T + bp
    log_probs = torch.log_softmax(logits, dim=1)

    
    values = torch.tanh(X @ wv + bv)

    
    policy_loss = -(pi * log_probs).sum(dim=1).mean()

    
    value_loss = ((values - z) ** 2).mean()

    
    regularization = l2_coefficient * (
        wp.square().sum()
        + bp.square().sum()
        + wv.square().sum()
        + bv.square().sum()
    )

    
    loss = policy_loss + value_loss + regularization

    
    gradients = torch.autograd.grad(
        loss, (wp, bp, wv, bv)
    )

    
    with torch.no_grad():
        new_wp = wp - learning_rate * gradients[0]
        new_bp = bp - learning_rate * gradients[1]
        new_wv = wv - learning_rate * gradients[2]
        new_bv = bv - learning_rate * gradients[3]

    return (
        loss.detach(),
        new_wp.detach(),
        new_bp.detach(),
        new_wv.detach(),
        new_bv.detach(),
    )
