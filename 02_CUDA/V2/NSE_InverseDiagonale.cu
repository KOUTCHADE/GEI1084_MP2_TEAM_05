
#include "NSE_V1.h"

// Kernel 1 : calcul de D inverse
__global__ void inverse_diagonal(
    const float* D,
    float* Dinv,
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

    // Inversion des elements diagonaux
    if (row == col)
    {
        Dinv[idx] = 1.0f / D[idx];
    }
    else
    {
        Dinv[idx] = 0.0f;
    }
}

// Fonction de lancement du kernel
LaunchCfg launch_inverse_diagonal(
    const float* d_D,
    float* d_Dinv,
    int N)
{
    const dim3 block(16, 16);

    const dim3 grid(
        ceil_div(N, 16),
        ceil_div(N, 16)
    );

    inverse_diagonal << <grid, block >> > (
        d_D, d_Dinv, N
        );

    CUDA_CHECK_LAUNCH();

    return { grid, block, 0 };
}
