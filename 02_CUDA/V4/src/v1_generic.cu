// GEI1084 MP2 - V1 : reference CUDA generique, residente sur le GPU.
// Chaine : A = H^T H (GEMM) -> decomposition (D^-1 dense, E dense) -> T1 = D^-1 E (GEMM)
//          -> T2 = T1 D^-1 (GEMM) -> A^-1_(2) = D^-1 - T2.   5 lancements, intermediaires en memoire globale.
// Le GEMM reprend le noyau tuile T = 16 retenu au Lab 6 (deux tuiles partagees, deux barrieres),
// generalise aux matrices rectangulaires et a op(A) = A^T pour la matrice de Gram.
#include "mp2_kernels.h"
#include "mp2_cuda.h"

constexpr int TILE = 16;

__global__ void gemm_tiled(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
                           int M, int N, int Kd, bool transA) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;          // 0..M-1
    const int col = blockIdx.x * TILE + tx;          // 0..N-1
    float sum = 0.0f;
    for (int p = 0; p < (Kd + TILE - 1) / TILE; ++p) {
        const int aCol = p * TILE + tx;              // indice de sommation charge par ce fil pour op(A)
        const int bRow = p * TILE + ty;
        float a = 0.0f;
        if (row < M && aCol < Kd) a = transA ? A[(size_t)aCol * M + row] : A[(size_t)row * Kd + aCol];
        As[ty][tx] = a;
        Bs[ty][tx] = (bRow < Kd && col < N) ? B[(size_t)bRow * N + col] : 0.0f;
        __syncthreads();                             // tuiles completes (RAW)
#pragma unroll
        for (int k = 0; k < TILE; ++k) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();                             // lectures terminees avant ecrasement (WAR)
    }
    if (row < M && col < N) C[(size_t)row * N + col] = sum;
}

__global__ void v1_decompose(const float* __restrict__ A, float* __restrict__ Dinv, float* __restrict__ E, int K) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K || j >= K) return;
    const float a = A[i * K + j];
    Dinv[i * K + j] = (i == j) ? 1.0f / a : 0.0f;    // D^-1 stockee comme matrice dense (approche generique)
    E[i * K + j]    = (i == j) ? 0.0f : a;
}

__global__ void v1_sub(const float* __restrict__ Dinv, const float* __restrict__ T2, float* __restrict__ Ainv2, int K) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K && j < K) Ainv2[i * K + j] = Dinv[i * K + j] - T2[i * K + j];
}

void launch_gemm_tiled(const float* A, const float* B, float* C, int M, int N, int Kd, bool transA, cudaStream_t s) {
    dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_tiled<<<grid, block, 0, s>>>(A, B, C, M, N, Kd, transA);
}
void launch_v1_decompose(const float* A, float* Dinv, float* E, int K, cudaStream_t s) {
    dim3 block(16, 16), grid((K + 15) / 16, (K + 15) / 16);
    v1_decompose<<<grid, block, 0, s>>>(A, Dinv, E, K);
}
void launch_v1_sub(const float* Dinv, const float* T2, float* Ainv2, int K, cudaStream_t s) {
    dim3 block(16, 16), grid((K + 15) / 16, (K + 15) / 16);
    v1_sub<<<grid, block, 0, s>>>(Dinv, T2, Ainv2, K);
}
