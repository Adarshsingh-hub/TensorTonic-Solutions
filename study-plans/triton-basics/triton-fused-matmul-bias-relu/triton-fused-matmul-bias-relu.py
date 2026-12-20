
import torch
import triton
import triton.language as tl


@triton.jit
def fused_matmul_bias_relu_kernel(
    a_ptr, b_ptr, bias_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Identify output tile
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    # Generate indices
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # FP32 accumulator
    acc = tl.zeros(
        (BLOCK_M, BLOCK_N),
        dtype=tl.float32
    )

    # Tiled matrix multiplication
    for k in range(tl.cdiv(K, BLOCK_K)):

        k_indices = k * BLOCK_K + offs_k

        a = tl.load(
            a_ptr
            + offs_m[:, None] * stride_am
            + k_indices[None, :] * stride_ak,
            mask=(offs_m[:, None] < M)
            & (k_indices[None, :] < K),
            other=0.0
        )

        b = tl.load(
            b_ptr
            + k_indices[:, None] * stride_bk
            + offs_n[None, :] * stride_bn,
            mask=(k_indices[:, None] < K)
            & (offs_n[None, :] < N),
            other=0.0
        )

        acc = tl.dot(
            a, b, acc,
            input_precision="ieee"
        )

    # Load and broadcast bias
    bias = tl.load(
        bias_ptr + offs_n,
        mask=offs_n < N,
        other=0.0
    )

    acc = acc + bias[None, :]

    # Apply ReLU
    acc = tl.maximum(acc, 0.0)

    # Store final output
    tl.store(
        c_ptr
        + offs_m[:, None] * stride_cm
        + offs_n[None, :] * stride_cn,
        acc,
        mask=(offs_m[:, None] < M)
        & (offs_n[None, :] < N)
    )


def solve(
    A: torch.Tensor,
    B: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor
) -> None:

    M, K = A.shape
    K2, N = B.shape

    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = 32

    grid = (
        triton.cdiv(M, BLOCK_M),
        triton.cdiv(N, BLOCK_N)
    )

    fused_matmul_bias_relu_kernel[grid](
        A, B, bias, out,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
