// GEI1084 MP2 - V3 : fusion et suppression du stockage intermediaire.
// Candidat F1 : Gram (GEMM) + UN noyau NSE2 lisant A : A^-1_(2),ij = d_i si i = j, -A_ij d_i d_j sinon.
//               2 lancements ; A reste en memoire globale ; d, T1, T2 n'existent plus.
// Candidat F2 (retenu) : UN seul noyau par instance : un bloc 32x32 charge H (256x32 = 32 Ko) en memoire
//               partagee, calcule A_ij = sum_n H_ni H_nj, publie la diagonale en memoire partagee, puis
//               ecrit A^-1_(2). 1 lancement, aucun intermediaire en memoire globale. Le meme noyau traite
//               un lot : blockIdx.x = indice de l'instance r (utilise par V4).
#include "mp2_kernels.h"
#include "mp2_cuda.h"

__global__ void v3_nse2_from_A(const float* __restrict__ A, float* __restrict__ Ainv2, int K) {
    const int i = threadIdx.y, j = threadIdx.x;
    if (i >= K || j >= K) return;
    const float di = 1.0f / A[i * K + i], dj = 1.0f / A[j * K + j];
    Ainv2[i * K + j] = (i == j) ? di : -A[i * K + j] * di * dj;
}

__global__ void __launch_bounds__(1024) v3_fused_gram_nse2(const float* __restrict__ Hb, float* __restrict__ Ainv2b) {
    __shared__ float Hs[NBS][KU];        // 32 Ko : toute la matrice H de l'instance
    __shared__ float diagA[KU];
    const int tx = threadIdx.x, ty = threadIdx.y;                 // j = tx (colonne), i = ty (ligne)
    const int tid = ty * KU + tx;
    const float* H = Hb + (size_t)blockIdx.x * NBS * KU;          // instance r = blockIdx.x
    float* Ainv2 = Ainv2b + (size_t)blockIdx.x * KU * KU;
    for (int e = tid; e < NBS * KU; e += KU * KU) Hs[e / KU][e % KU] = H[e];   // chargement regroupe
    __syncthreads();
    float a = 0.0f;
#pragma unroll 8
    for (int n = 0; n < NBS; ++n) a += Hs[n][ty] * Hs[n][tx];    // Hs[n][ty] : diffusion ; Hs[n][tx] : banques distinctes
    if (tx == ty) diagA[ty] = a;
    __syncthreads();                                              // diagonale complete avant usage
    const float di = 1.0f / diagA[ty], dj = 1.0f / diagA[tx];
    Ainv2[ty * KU + tx] = (tx == ty) ? di : -a * di * dj;
}

void launch_v3_nse2_from_A(const float* A, float* Ainv2, int K, cudaStream_t s) {
    v3_nse2_from_A<<<1, dim3(32, 32), 0, s>>>(A, Ainv2, K);
}
void launch_v3_fused(const float* Hb, float* Ainv2b, int nJobs, cudaStream_t s) {
    v3_fused_gram_nse2<<<nJobs, dim3(KU, KU), 0, s>>>(Hb, Ainv2b);
}
