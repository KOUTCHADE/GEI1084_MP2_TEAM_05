// GEI1084 - Laboratoire 6 : K1, un fil par élément C[row][col].
#include "cuda_helpers.h"

// Taille de bloc 2D de K1 (16 x 16 = 256 fils, multiple de 32).
static constexpr int K1_BX = 16;
static constexpr int K1_BY = 16;

// threadIdx.x -> colonne, threadIdx.y -> ligne : des fils voisins d'un même warp
// écrivent des colonnes consécutives de C et lisent B[k*N + col] consécutifs
// (accès coalescés); A[row*N + k] est la même adresse pour le warp (diffusion).
__global__ void mm_k1_element(const float* __restrict__ A,
                              const float* __restrict__ B,
                              float* __restrict__ C, int N)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;  // grille plafond : fils hors matrice inactifs

    float sum = 0.0f;
    for (int k = 0; k < N; ++k)
        sum += A[row * N + k] * B[k * N + col];  // produit scalaire ligne(A) . colonne(B)
    C[row * N + col] = sum;
}

LaunchCfg launch_k1_element(const float* dA, const float* dB, float* dC, int N)
{
    const dim3 block(K1_BX, K1_BY);
    const dim3 grid(ceil_div(N, K1_BX), ceil_div(N, K1_BY));
    mm_k1_element<<<grid, block>>>(dA, dB, dC, N);
    CUDA_CHECK_LAUNCH();
    return {grid, block, 0};
}
