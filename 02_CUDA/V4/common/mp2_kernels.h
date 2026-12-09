// GEI1084 MP2 - Interfaces des lanceurs V1..V4 (toutes les matrices : float32, ligne-majeur, memoire device).
#pragma once
#include <cuda_runtime.h>
// ---- V1 : chaine generique (GEMM tuile du Lab 6) ----
// C[M x N] = op(A)[M x Kd] * B[Kd x N] ; op(A) = A^T si transA (A stockee Kd x M)
void launch_gemm_tiled(const float* A, const float* B, float* C, int M, int N, int Kd, bool transA, cudaStream_t s = 0);
void launch_v1_decompose(const float* A, float* Dinv, float* E, int K, cudaStream_t s = 0);   // Dinv, E denses K x K
void launch_v1_sub(const float* Dinv, const float* T2, float* Ainv2, int K, cudaStream_t s = 0);
// ---- V1 de l'equipe (noyaux du coequipier, V1/src/v1_team.cu) ----
void launch_v1t_inverse_diagonal(const float* A, float* Dinv, int N, cudaStream_t s = 0);
void launch_v1t_offdiag(const float* A, float* E, int N, cudaStream_t s = 0);
void launch_v1t_k1(const float* A, const float* B, float* C, int N, cudaStream_t s = 0);
void launch_v1t_subtract(const float* A, const float* B, float* C, int N, cudaStream_t s = 0);
// ---- V2 : exploitation de la structure diagonale ----
void launch_v2_dinv(const float* A, float* dinv, int K, cudaStream_t s = 0);                    // vecteur K
void launch_v2_scale_rows(const float* A, const float* dinv, float* T1, int K, cudaStream_t s = 0);
void launch_v2_scale_cols_sub(const float* T1, const float* dinv, float* T2, float* Ainv2, int K, cudaStream_t s = 0);
void launch_v2_rowwise(const float* A, float* T1, float* T2, float* Ainv2, int K, cudaStream_t s = 0); // alternative : 1 fil / ligne
// ---- V3 : fusion ----
void launch_v3_nse2_from_A(const float* A, float* Ainv2, int K, cudaStream_t s = 0);          // candidat F1 (apres Gram)
void launch_v3_fused(const float* Hb, float* Ainv2b, int nJobs, cudaStream_t s = 0);          // candidat F2 : Gram + NSE2, 1 bloc / instance
