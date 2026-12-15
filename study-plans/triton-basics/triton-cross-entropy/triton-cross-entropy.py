
import torch
import triton
import triton.language as tl


@triton.jit
def cross_entropy_kernel(
    logits_ptr, target_ptr, loss_out_ptr,
    stride_logits_row,
    B, C,
    BLOCK_SIZE: tl.constexpr,
):
    # Step 1: Identify the row
    row = tl.program_id(0)

    # Step 2: Generate column indices
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < C

    # Step 3: Load logits
    logits = tl.load(
        logits_ptr + row * stride_logits_row + cols,
        mask=mask,
        other=-float("inf")
    )

    # Step 4: Stable log-sum-exp
    row_max = tl.max(logits, axis=0)
    shifted = logits - row_max

    exp_sum = tl.sum(tl.exp(shifted), axis=0)
    lse = row_max + tl.log(exp_sum)

    # Step 5: Load target class logit
    target = tl.load(target_ptr + row)

    target_logit = tl.load(
        logits_ptr + row * stride_logits_row + target
    )

    # Step 6: Calculate row loss
    row_loss = lse - target_logit

    # Step 7: Accumulate row losses
    tl.atomic_add(loss_out_ptr, row_loss)


def solve(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss_out: torch.Tensor
) -> None:

    B, C = logits.shape

    BLOCK_SIZE = triton.next_power_of_2(C)

    loss_out.zero_()

    grid = (B,)

    cross_entropy_kernel[grid](
        logits, target, loss_out,
        logits.stride(0),
        B, C,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    # Step 8: Mean reduction
    loss_out.div_(B)
