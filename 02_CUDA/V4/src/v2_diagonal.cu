// GEI1084 MP2 - V2 : exploitation de la structure diagonale de D^-1.
// (D^-1 E)_ij = d_i E_ij  et  (T1 D^-1)_ij = (T1)_ij d_j  avec d_i = 1/A_ii.
// Un GEMM dense 32x32 coute K^3 = 32 768 MAC ; une mise a l'echelle diagonale K^2 = 1 024 multiplications.
// Organisation retenue (B) : 1 fil par element (bloc 32x32), D^-1 stockee comme VECTEUR de K floats,
// E jamais materialisee (E_ij = A_ij pour i != j, 0 sinon).
// Organisation alternative (A), mesuree pour comparaison : 1 fil par ligne (32 fils), boucle sur j.
#include "mp2_kernels.h"
#include "mp2_cuda.h"

__global__ void v2_dinv(const float* __restrict__ A, float* __restrict__ dinv, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K) dinv[i] = 1.0f / A[i * K + i];
}
__global__ void v2_scale_rows(const float* __restrict__ A, const float* __restrict__ dinv, float* __restrict__ T1, int K) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < K && j < K) T1[i * K + j] = (i == j) ? 0.0f : dinv[i] * A[i * K + j];   // T1 = D^-1 E
}
__global__ void v2_scale_cols_sub(const float* __restrict__ T1, const float* __restrict__ dinv,
                                  float* __restrict__ T2, float* __restrict__ Ainv2, int K) {
    const int i = blockIdx.y * blockDim.y + threadIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K || j >= K) return;
    const float t2 = T1[i * K + j] * dinv[j];                                          // T2 = T1 D^-1
    T2[i * K + j] = t2;
    Ainv2[i * K + j] = ((i == j) ? dinv[i] : 0.0f) - t2;                               // D^-1 - T2
}
__global__ void v2_rowwise(const float* __restrict__ A, float* __restrict__ T1, float* __restrict__ T2,
                           float* __restrict__ Ainv2, int K) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= K) return;
    const float di = 1.0f / A[i * K + i];
    for (int j = 0; j < K; ++j) {                    // acces A[i*K+j] : pas de K entre fils voisins (non regroupe)
        const float dj = 1.0f / A[j * K + j];
        const float t1 = (i == j) ? 0.0f : di * A[i * K + j];
        const float t2 = t1 * dj;
        T1[i * K + j] = t1; T2[i * K + j] = t2;
        Ainv2[i * K + j] = ((i == j) ? di : 0.0f) - t2;
    }
}
void launch_v2_dinv(const float* A, float* dinv, int K, cudaStream_t s) { v2_dinv<<<1, 32, 0, s>>>(A, dinv, K); }
void launch_v2_scale_rows(const float* A, const float* dinv, float* T1, int K, cudaStream_t s) {
    dim3 b(32, 32), g((K + 31) / 32, (K + 31) / 32); v2_scale_rows<<<g, b, 0, s>>>(A, dinv, T1, K);
}
void launch_v2_scale_cols_sub(const float* T1, const float* dinv, float* T2, float* Ainv2, int K, cudaStream_t s) {
    dim3 b(32, 32), g((K + 31) / 32, (K + 31) / 32); v2_scale_cols_sub<<<g, b, 0, s>>>(T1, dinv, T2, Ainv2, K);
}
void launch_v2_rowwise(const float* A, float* T1, float* T2, float* Ainv2, int K, cudaStream_t s) {
    v2_rowwise<<<1, 32, 0, s>>>(A, T1, T2, Ainv2, K);
}
