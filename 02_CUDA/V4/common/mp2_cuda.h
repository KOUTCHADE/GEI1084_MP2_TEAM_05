// GEI1084 MP2 - En-tete minimal pour les fichiers .cu (noyaux et lanceurs) : verification CUDA et dimensions.
// Aucun en-tete STL ici : nvcc 11.2 + MSVC 14.29 (labo) echoue sur la STL dans un .cu.
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d : %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)
#define CUDA_CHECK_KERNEL() do { CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); } while (0)

constexpr int NBS = 256;   // antennes
constexpr int KU  = 32;    // utilisateurs
constexpr double TOL_REL_F = 1e-5;   // max(1e-5, 4*sqrt(NBS)*2^-24 = 3.8e-6)

