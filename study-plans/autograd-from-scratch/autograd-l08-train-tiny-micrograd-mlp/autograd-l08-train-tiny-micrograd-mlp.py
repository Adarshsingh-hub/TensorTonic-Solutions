
import torch

def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int
) -> tuple:
    """
    Returns final predictions, final loss, trained weights,
    trained biases, and pre-update loss history.
    """

    # 1. Make copies of weights and biases
    trained_weights = [w.clone() for w in weights]
    trained_biases = [b.clone() for b in biases]

    num_layers = len(trained_weights)

    loss_history = []

    # 2. Forward propagation
    def forward():

        activations = [inputs]

        for W, b in zip(trained_weights, trained_biases):

            z = activations[-1] @ W.T + b

            h = torch.tanh(z)

            activations.append(h)

        predictions = activations[-1].squeeze(-1)

        loss = ((predictions - targets) ** 2).sum()

        return predictions, loss, activations

    # 3. Training loop
    for _ in range(steps):

        # Forward pass
        predictions, loss, activations = forward()

        # Record loss BEFORE updating parameters
        loss_history.append(loss.clone())

        # 4. Backpropagation

        # Gradient of loss with respect to final predictions
        delta = (
            2 * (predictions - targets)
        ).unsqueeze(-1)

        # Derivative of final tanh
        delta = delta * (1 - activations[-1] ** 2)

        # Store gradients for every layer
        grad_weights = [None] * num_layers
        grad_biases = [None] * num_layers

        # Traverse layers backwards
        for l in reversed(range(num_layers)):

            # Weight gradient
            grad_weights[l] = delta.T @ activations[l]

            # Bias gradient
            grad_biases[l] = delta.sum(dim=0)

            # Propagate error to previous layer
            if l > 0:

                delta = delta @ trained_weights[l]

                delta = delta * (
                    1 - activations[l] ** 2
                )

        # 5. Update all parameters simultaneously
        for l in range(num_layers):

            trained_weights[l] = (
                trained_weights[l]
                - learning_rate * grad_weights[l]
            )

            trained_biases[l] = (
                trained_biases[l]
                - learning_rate * grad_biases[l]
            )

    # 6. Final forward pass using trained parameters
    predictions, final_loss, _ = forward()

    return (
        predictions,
        final_loss,
        trained_weights,
        trained_biases,
        loss_history
    )
