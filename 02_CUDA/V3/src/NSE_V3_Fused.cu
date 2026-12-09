#include <cuda_runtime.h>

__global__ void nse2_fused(
    const float* dinv,
    const float* E,
    float* Ainv2,
    int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= N || col >= N) {
        return;
    }

    const int index = row * N + col;

    // Ancien noyau 2 de la V2B : mise à l'échelle par ligne.
    const float t1 = dinv[row] * E[index];

    // Ancien noyau 3 de la V2B : mise à l'échelle par colonne.
    const float t2 = t1 * dinv[col];

    // Ancien noyau 4 de la V2B : soustraction finale.
    const float diag = (row == col) ? dinv[row] : 0.0f;
    Ainv2[index] = diag - t2;
}
cudaError_t launch_nse2_fused(
    const float* d_dinv,
    const float* d_E,
    float* d_Ainv2,
    int N)
{
    const dim3 block(16, 16);
    const dim3 grid(
        (N + block.x - 1) / block.x,
        (N + block.y - 1) / block.y
    );

    nse2_fused<<<grid, block>>>(d_dinv, d_E, d_Ainv2, N);
    return cudaGetLastError();
}