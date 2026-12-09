// GEI1084 MP2 - V1 de l'equipe (implementation d'un coequipier, dossier V1_equipe/), portee dans le
// banc d'essai commun pour etre validee et mesuree avec le meme protocole que V1..V4.
// Noyaux repris tels quels (seul ajout : parametre de stream) :
//   inverse_diagonal  (NSE_InverseDiagonale.cu) : D^-1 dense, un fil par element 32x32
//   mm_k1_element     (MM_K1_Element.cu, Lab 6)  : GEMM naif, un fil par element de C
//   matrix_subtract   (NSE_Subtract.cu)          : C = A - B element par element
// Dans le programme du coequipier, A et la decomposition A = D + E viennent de l'hote (MATLAB) ;
// pour une chaine residente sur le GPU comparable a V1, la Gram (GEMM tuile, comme V1) et
// l'extraction de E (noyau v1t_offdiag, equivalent GPU de la boucle hote) sont ajoutees.
#include "mp2_kernels.h"
#include "mp2_cuda.h"

__global__ void inverse_diagonal(const float* D, float* Dinv, int N) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;
    const int idx = row * N + col;
    Dinv[idx] = (row == col) ? 1.0f / D[idx] : 0.0f;       // ne lit que la diagonale de l'entree
}
__global__ void v1t_offdiag(const float* A, float* E, int N) {   // E = A - diag(A) (boucle hote du coequipier)
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;
    E[row * N + col] = (row == col) ? 0.0f : A[row * N + col];
}
__global__ void mm_k1_element(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) sum += A[row * N + k] * B[k * N + col];
    C[row * N + col] = sum;
}
__global__ void matrix_subtract(const float* A, const float* B, float* C, int N) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N || col >= N) return;
    const int idx = row * N + col;
    C[idx] = A[idx] - B[idx];
}
static dim3 g16(int N) { return dim3((N + 15) / 16, (N + 15) / 16); }
void launch_v1t_inverse_diagonal(const float* A, float* Dinv, int N, cudaStream_t s) { inverse_diagonal<<<g16(N), dim3(16, 16), 0, s>>>(A, Dinv, N); }
void launch_v1t_offdiag(const float* A, float* E, int N, cudaStream_t s) { v1t_offdiag<<<g16(N), dim3(16, 16), 0, s>>>(A, E, N); }
void launch_v1t_k1(const float* A, const float* B, float* C, int N, cudaStream_t s) { mm_k1_element<<<g16(N), dim3(16, 16), 0, s>>>(A, B, C, N); }
void launch_v1t_subtract(const float* A, const float* B, float* C, int N, cudaStream_t s) { matrix_subtract<<<g16(N), dim3(16, 16), 0, s>>>(A, B, C, N); }
