#pragma once
#include <cuda_runtime.h>
// Execute une fois le lot complet (H2D + noyaux + D2H) avec S streams ; retourne le temps CUDA Events (ms).
// hH et hOut doivent etre en memoire hote verrouillee (cudaMallocHost) pour permettre les copies asynchrones.
float v4_run_once(const float* hH, float* hOut, float* dH, float* dOut, int B, int S, bool chunk,
                  cudaStream_t* st, cudaEvent_t start, cudaEvent_t stop, cudaEvent_t* joinEv);
