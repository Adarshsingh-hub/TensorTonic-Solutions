import torch
import torch.nn.functional as F

def parameter_matched_swiglu(
    x: torch.Tensor, w_g: torch.Tensor, w_v: torch.Tensor,
    w_o: torch.Tensor, base_params: int,
) -> dict:
    
    d = x.shape[-1]
    H = w_g.shape[1]

    h = min(H, max(1, (2*base_params+3*d)//(6*d)))

    W_g = w_g[:, :h].float()
    W_v = w_v[:, :h].float()
    W_o = w_o[:h, :].float()

    x_float = x.float()

    gate = F.silu(x_float @ W_g)
    value = x_float @ W_v

    output = (gate * value) @W_o
    output = output.to(x.dtype)

    return{
        "output":output,
        "hidden_width": h,
        "parameter_count": 3*d*h,
    
    }
