
#include "NSE_V1.h"

// Kernel 4 : soustraction matricielle
__global__ void matrix_subtract(
    const float* A,
    const float* B,
    float* C,
    int N)
{
    const int col =
        blockIdx.x * blockDim.x + threadIdx.x;

    const int row =
        blockIdx.y * blockDim.y + threadIdx.y;

    // Verification des limites
    if (row >= N || col >= N)
        return;

    const int idx = row * N + col;

    // Soustraction element par element
    C[idx] = A[idx] - B[idx];
}

// Fonction de lancement du kernel
LaunchCfg launch_subtract(
    const float* d_A,
    const float* d_B,
    float* d_C,
    int N)
{
    const dim3 block(16, 16);

    const dim3 grid(
        ceil_div(N, 16),
        ceil_div(N, 16)
    );

    matrix_subtract << <grid, block >> > (
        d_A, d_B, d_C, N
        );

    CUDA_CHECK_LAUNCH();

    return { grid, block, 0 };
}
