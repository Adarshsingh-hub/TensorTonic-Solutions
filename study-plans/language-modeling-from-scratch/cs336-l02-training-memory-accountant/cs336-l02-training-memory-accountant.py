
from math import prod

def memory_accountant(
    param_shapes: list[list[int]],
    param_bytes_per_element: int,
    grad_bytes_per_element: int,
    activation_shapes: list[list[int]],
    activation_bytes_per_element: int,
    optimizer: str,
    optimizer_bytes_per_element: int,
) -> dict:

    
    param_elements = sum(
        prod(shape) for shape in param_shapes
    )

    activation_elements = sum(
        prod(shape) for shape in activation_shapes
    )

    
    parameters = param_elements * param_bytes_per_element
    gradients = param_elements * grad_bytes_per_element
    activations = activation_elements * activation_bytes_per_element

    
    state_multiplier = {
        "sgd": 0,
        "adagrad": 1,
        "adam": 2
    }[optimizer]

    optimizer_state = (
        param_elements
        * optimizer_bytes_per_element
        * state_multiplier
    )

    
    total = (
        parameters
        + gradients
        + activations
        + optimizer_state
    )

    return {
        "parameters": parameters,
        "gradients": gradients,
        "activations": activations,
        "optimizer_state": optimizer_state,
        "total": total
    }
