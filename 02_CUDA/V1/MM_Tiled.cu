// GEI1084 - Laboratoire 6 : noyau tuilé généralisé (mémoire partagée), T ∈ {2,4,8,16}.
#include "cuda_helpers.h"


// P = ceil(N / TILE) phases.
template <int TILE>
__global__ void mm_tiled(const float* __restrict__ A,
                         const float* __restrict__ B,
                         float* __restrict__ C, int N)
{
    __shared__ float As[TILE][TILE];  
    __shared__ float Bs[TILE][TILE]; 

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;  
    const int col = blockIdx.x * TILE + tx;  
    const int phases = (N + TILE - 1) / TILE;

    float sum = 0.0f;
    for (int p = 0; p < phases; ++p) {
        // Chargements coopératifs : chaque fil charge 1 élément de A et 1 de B.
        const int aCol = p * TILE + tx;
        const int bRow = p * TILE + ty;
        As[ty][tx] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;  // zéro hors bornes
        Bs[ty][tx] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;

        // les tuiles doivent être complètes
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k)
            sum += As[ty][k] * Bs[k][tx];

      
        __syncthreads();
    }

    if (row < N && col < N) C[row * N + col] = sum;
}

template <int TILE>
static LaunchCfg launch_tiled_t(const float* dA, const float* dB, float* dC, int N)
{
    const dim3 block(TILE, TILE);
    const dim3 grid(ceil_div(N, TILE), ceil_div(N, TILE));
    mm_tiled<TILE><<<grid, block>>>(dA, dB, dC, N);
    CUDA_CHECK_LAUNCH();
    return {grid, block, 2u * TILE * TILE * sizeof(float)};
}

bool launch_tiled(int tile, const float* dA, const float* dB, float* dC, int N, LaunchCfg* cfg)
{
    LaunchCfg c{};
    switch (tile) {
        case 2:  c = launch_tiled_t<2>(dA, dB, dC, N);  break;
        case 4:  c = launch_tiled_t<4>(dA, dB, dC, N);  break;
        case 8:  c = launch_tiled_t<8>(dA, dB, dC, N);  break;
        case 16: c = launch_tiled_t<16>(dA, dB, dC, N); break;
        default: return false;
    }
    if (cfg) *cfg = c;
    return true;
}
