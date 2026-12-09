// GEI1084 MP2 - Programme hote commun pour V1, V2, V3 et V4.
// Lit la realisation figee produite par MATLAB (ordre ligne-majeur), execute les architectures,
// valide chaque resultat contre la reference MATLAB (double), chronometre avec CUDA Events et ecrit
// des CSV. Usage :
//   mp2.exe --mode query|validate|time|v4|v4sweep|profile [--version v1|v1t|v2|v2row|v3f1|v3f2|v4]
//           --data <dossier MATLAB> --out <dossier resultats> --id <MP2_identity.txt>
#include "mp2_common.h"
#include "mp2_kernels.h"
#include "v4_batch.h"
#include <cstring>

struct Args { std::string mode = "validate", version = "all", data = "data", out = "out", id = "MP2_identity.txt", gran = "all"; int reps = 200, warm = 20, streams = 0; };
static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--mode") a.mode = v; else if (k == "--version") a.version = v; else if (k == "--data") a.data = v;
        else if (k == "--out") a.out = v; else if (k == "--id") a.id = v; else if (k == "--reps") a.reps = std::atoi(v.c_str());
        else if (k == "--warm") a.warm = std::atoi(v.c_str());
        else if (k == "--streams") a.streams = std::atoi(v.c_str()); else if (k == "--gran") a.gran = v;   // filtres V4 (sanitizer)
    }
    return a;
}
static std::string P(const std::string& d, const std::string& f) { return d + "/" + f; }

struct Ctx {
    std::string token; unsigned seed = 0; int B = 0;
    std::vector<float> H;                                   // 256 x 32
    std::vector<double> rA, rDinv, rT1, rT2, rAinv2;        // references MATLAB 32 x 32
};
static Ctx load(const Args& a) {
    Ctx c;
    auto id = read_kv(a.id); c.token = id["MP2_TOKEN"]; c.seed = (unsigned)std::stoul(id["SEED"]);
    auto meta = read_kv(P(a.data, "meta.txt"));
    if ((unsigned)std::stoul(meta["SEED"]) != c.seed) throw std::runtime_error("SEED de MP2_identity.txt different de celui des donnees MATLAB");
    if (std::stoi(meta["N"]) != NBS || std::stoi(meta["K"]) != KU) throw std::runtime_error("Dimensions N/K inattendues");
    c.B = std::stoi(meta["B"]);
    c.H = read_bin<float>(P(a.data, "H.f32"), (size_t)NBS * KU);
    const size_t kk = (size_t)KU * KU;
    c.rA = read_bin<double>(P(a.data, "ref_A.f64"), kk);       c.rDinv = read_bin<double>(P(a.data, "ref_Dinv.f64"), kk);
    c.rT1 = read_bin<double>(P(a.data, "ref_T1.f64"), kk);     c.rT2 = read_bin<double>(P(a.data, "ref_T2.f64"), kk);
    c.rAinv2 = read_bin<double>(P(a.data, "ref_Ainv2.f64"), kk);
    std::printf("MP2_TOKEN=%s,SEED=%u,NBS=%d,K=%d,B=%d\n", c.token.c_str(), c.seed, NBS, KU, c.B);
    return c;
}

// ---------------------------------------------------------------- buffers device d'une instance
struct Dev {
    float *H = nullptr, *A = nullptr, *Dinv = nullptr, *E = nullptr, *T1 = nullptr, *T2 = nullptr, *Ainv2 = nullptr, *dinv = nullptr;
    void alloc() {
        CUDA_CHECK(cudaMalloc(&H, sizeof(float) * NBS * KU));
        for (float** p : {&A, &Dinv, &E, &T1, &T2, &Ainv2}) CUDA_CHECK(cudaMalloc(p, sizeof(float) * KU * KU));
        CUDA_CHECK(cudaMalloc(&dinv, sizeof(float) * KU));
    }
    void poison() {   // sentinelle NaN : un resultat non ecrit est detecte a la validation
        for (float* p : {A, Dinv, E, T1, T2, Ainv2}) CUDA_CHECK(cudaMemset(p, 0xFF, sizeof(float) * KU * KU));
        CUDA_CHECK(cudaMemset(dinv, 0xFF, sizeof(float) * KU));
    }
    void release() { for (float* p : {H, A, Dinv, E, T1, T2, Ainv2, dinv}) cudaFree(p); }
};
static std::vector<float> d2h(const float* d, size_t n) { std::vector<float> h(n); CUDA_CHECK(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost)); return h; }

// ---------------------------------------------------------------- les chaines (une instance)
static int chain_v1(Dev& d, cudaEvent_t* ev) {        // 5 lancements ; ev (optionnel) : 6 evenements de frontiere
    if (ev) cudaEventRecord(ev[0]);
    launch_gemm_tiled(d.H, d.H, d.A, KU, KU, NBS, true);    if (ev) cudaEventRecord(ev[1]);   // A = H^T H
    launch_v1_decompose(d.A, d.Dinv, d.E, KU);              if (ev) cudaEventRecord(ev[2]);   // D^-1, E denses
    launch_gemm_tiled(d.Dinv, d.E, d.T1, KU, KU, KU, false); if (ev) cudaEventRecord(ev[3]);  // T1 = D^-1 E
    launch_gemm_tiled(d.T1, d.Dinv, d.T2, KU, KU, KU, false); if (ev) cudaEventRecord(ev[4]); // T2 = T1 D^-1
    launch_v1_sub(d.Dinv, d.T2, d.Ainv2, KU);               if (ev) cudaEventRecord(ev[5]);   // D^-1 - T2
    return 5;
}
static int chain_v1t(Dev& d, cudaEvent_t* ev) {       // V1 de l'equipe : 6 lancements, ev : 7 evenements
    if (ev) cudaEventRecord(ev[0]);
    launch_gemm_tiled(d.H, d.H, d.A, KU, KU, NBS, true);    if (ev) cudaEventRecord(ev[1]);   // A = H^T H (ajout)
    launch_v1t_inverse_diagonal(d.A, d.Dinv, KU);           if (ev) cudaEventRecord(ev[2]);   // D^-1 dense
    launch_v1t_offdiag(d.A, d.E, KU);                       if (ev) cudaEventRecord(ev[3]);   // E (boucle hote portee)
    launch_v1t_k1(d.Dinv, d.E, d.T1, KU);                   if (ev) cudaEventRecord(ev[4]);   // T1 = D^-1 E (K1 naif)
    launch_v1t_k1(d.T1, d.Dinv, d.T2, KU);                  if (ev) cudaEventRecord(ev[5]);   // T2 = T1 D^-1 (K1 naif)
    launch_v1t_subtract(d.Dinv, d.T2, d.Ainv2, KU);         if (ev) cudaEventRecord(ev[6]);   // D^-1 - T2
    return 6;
}
static int chain_v2(Dev& d, cudaEvent_t* ev) {        // 4 lancements
    if (ev) cudaEventRecord(ev[0]);
    launch_gemm_tiled(d.H, d.H, d.A, KU, KU, NBS, true);    if (ev) cudaEventRecord(ev[1]);
    launch_v2_dinv(d.A, d.dinv, KU);                        if (ev) cudaEventRecord(ev[2]);
    launch_v2_scale_rows(d.A, d.dinv, d.T1, KU);            if (ev) cudaEventRecord(ev[3]);
    launch_v2_scale_cols_sub(d.T1, d.dinv, d.T2, d.Ainv2, KU); if (ev) cudaEventRecord(ev[4]);
    return 4;
}
static int chain_v2row(Dev& d, cudaEvent_t* ev) {     // alternative V2 (A) : 2 lancements
    if (ev) cudaEventRecord(ev[0]);
    launch_gemm_tiled(d.H, d.H, d.A, KU, KU, NBS, true);    if (ev) cudaEventRecord(ev[1]);
    launch_v2_rowwise(d.A, d.T1, d.T2, d.Ainv2, KU);        if (ev) cudaEventRecord(ev[2]);
    return 2;
}
static int chain_v3f1(Dev& d, cudaEvent_t* ev) {      // candidat F1 : 2 lancements
    if (ev) cudaEventRecord(ev[0]);
    launch_gemm_tiled(d.H, d.H, d.A, KU, KU, NBS, true);    if (ev) cudaEventRecord(ev[1]);
    launch_v3_nse2_from_A(d.A, d.Ainv2, KU);                if (ev) cudaEventRecord(ev[2]);
    return 2;
}
static int chain_v3f2(Dev& d, cudaEvent_t* ev) {      // candidat F2 retenu : 1 lancement
    if (ev) cudaEventRecord(ev[0]);
    launch_v3_fused(d.H, d.Ainv2, 1);                       if (ev) cudaEventRecord(ev[1]);
    return 1;
}
typedef int (*ChainFn)(Dev&, cudaEvent_t*);
struct Version { const char* name; ChainFn fn; std::vector<std::string> stages; };
static std::vector<Version> versions() {
    return {
        {"V1", chain_v1, {"gram_gemm_HtH", "decompose_Dinv_E_dense", "gemm_T1_DinvE", "gemm_T2_T1Dinv", "sub_Dinv_minus_T2"}},
        {"V1_equipe_K1", chain_v1t, {"gram_gemm_HtH", "inverse_diagonal", "offdiag_E", "k1_T1_DinvE", "k1_T2_T1Dinv", "matrix_subtract"}},
        {"V2", chain_v2, {"gram_gemm_HtH", "dinv_vector", "scale_rows_T1", "scale_cols_T2_and_sub"}},
        {"V2_alt_rowwise", chain_v2row, {"gram_gemm_HtH", "rowwise_T1_T2_Ainv2"}},
        {"V3_alt_F1_gram_plus_nse2", chain_v3f1, {"gram_gemm_HtH", "nse2_from_A"}},
        {"V3_F2_fused", chain_v3f2, {"fused_gram_nse2"}},
    };
}

// ---------------------------------------------------------------- mode query
static void mode_query() {
    int dev = 0; cudaDeviceProp p{}; CUDA_CHECK(cudaGetDevice(&dev)); CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    int rt = 0, drv = 0; cudaRuntimeGetVersion(&rt); cudaDriverGetVersion(&drv);
    std::printf("GPU=%s\nCC=%d.%d\nSM=%d\nmaxThreadsPerBlock=%d\nmaxThreadsPerSM=%d\nsharedMemPerBlock_KB=%zu\nsharedMemPerSM_KB=%zu\n"
                "regsPerSM=%d\nL2_MB=%.1f\nasyncEngineCount=%d\nconcurrentKernels=%d\nmemBusWidth_bits=%d\nCUDA_runtime=%d\nCUDA_driver=%d\n",
                p.name, p.major, p.minor, p.multiProcessorCount, p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor,
                p.sharedMemPerBlock / 1024, p.sharedMemPerMultiprocessor / 1024, p.regsPerMultiprocessor, p.l2CacheSize / 1048576.0,
                p.asyncEngineCount, p.concurrentKernels, p.memoryBusWidth, rt, drv);
}

// ---------------------------------------------------------------- mode validate (V1..V3)
static void mode_validate(const Args& a, const Ctx& c) {
    Dev d; d.alloc();
    const size_t kk = (size_t)KU * KU;
    // Controle d'interface : H lue par CUDA vs valeurs ecrites par MATLAB (indices MATLAB 1-bases)
    auto meta = read_kv(P(a.data, "meta.txt"));
    double h12 = std::stod(meta["H_1_2"]), h21 = std::stod(meta["H_2_1"]), hNK = std::stod(meta["H_256_32"]), sumH = std::stod(meta["SUM_H"]);
    double s = 0; for (float v : c.H) s += v;
    FILE* fx = std::fopen(P(a.out, "exchange_check.csv").c_str(), "w");
    std::fprintf(fx, "check,matlab_value,cuda_value,abs_diff,status\n");
    auto chk = [&](const char* n, double m, double g, double tol) { std::fprintf(fx, "%s,%.9g,%.9g,%.3e,%s\n", n, m, g, std::fabs(m - g), ps(std::fabs(m - g) <= tol)); };
    chk("H(1,2) = H[0*32+1]", h12, c.H[0 * KU + 1], 1e-6);
    chk("H(2,1) = H[1*32+0]", h21, c.H[1 * KU + 0], 1e-6);
    chk("H(256,32) = H[255*32+31]", hNK, c.H[255 * KU + 31], 1e-6);
    chk("sum(H(:))", sumH, s, 1e-3);
    std::fclose(fx);
    CUDA_CHECK(cudaMemcpy(d.H, c.H.data(), sizeof(float) * NBS * KU, cudaMemcpyHostToDevice));

    // ---- V1 : chaque intermediaire contre MATLAB
    d.poison(); chain_v1(d, nullptr); CUDA_CHECK_KERNEL();
    auto A1 = d2h(d.A, kk), Di1 = d2h(d.Dinv, kk), T11 = d2h(d.T1, kk), T21 = d2h(d.T2, kk), X1 = d2h(d.Ainv2, kk);
    FILE* f = std::fopen(P(a.out, "v1_validation.csv").c_str(), "w");
    std::fprintf(f, "quantity,max_abs_error,relative_frobenius_error,status\n");
    auto row = [&](FILE* ff, const char* q, ErrStat e) { std::fprintf(ff, "%s,%.6e,%.6e,%s\n", q, e.max_abs, e.rel_f, ps(e.pass)); std::printf("  %-40s max=%.3e relF=%.3e %s\n", q, e.max_abs, e.rel_f, ps(e.pass)); };
    std::printf("[V1] validation contre MATLAB\n");
    row(f, "A = H^T H (32x32)", compare(A1.data(), c.rA.data(), kk));
    row(f, "D^-1 (32x32 diagonale)", compare(Di1.data(), c.rDinv.data(), kk));
    row(f, "T1 = D^-1 E (32x32)", compare(T11.data(), c.rT1.data(), kk));
    row(f, "T2 = T1 D^-1 (32x32)", compare(T21.data(), c.rT2.data(), kk));
    row(f, "A^-1_(2) = D^-1 - T2 (32x32)", compare(X1.data(), c.rAinv2.data(), kk));
    std::fclose(f);
    write_bin(P(a.out, "ainv2_V1.f32"), X1.data(), kk);

    // ---- V1 de l'equipe (noyaux du coequipier) : chaque intermediaire contre MATLAB et contre V1
    d.poison(); chain_v1t(d, nullptr); CUDA_CHECK_KERNEL();
    auto Di1t = d2h(d.Dinv, kk), T11t = d2h(d.T1, kk), T21t = d2h(d.T2, kk), X1t = d2h(d.Ainv2, kk);
    f = std::fopen(P(a.out, "v1_team_validation.csv").c_str(), "w");
    std::fprintf(f, "quantity,max_abs_error,relative_frobenius_error,status\n");
    std::printf("[V1 equipe] noyaux du coequipier, validation contre MATLAB et V1\n");
    row(f, "D^-1 inverse_diagonal vs MATLAB", compare(Di1t.data(), c.rDinv.data(), kk));
    row(f, "T1 = D^-1 E mm_k1_element vs MATLAB", compare(T11t.data(), c.rT1.data(), kk));
    row(f, "T2 = T1 D^-1 mm_k1_element vs MATLAB", compare(T21t.data(), c.rT2.data(), kk));
    row(f, "A^-1_(2) matrix_subtract vs MATLAB", compare(X1t.data(), c.rAinv2.data(), kk));
    row(f, "A^-1_(2) V1 equipe vs V1", compare(X1t.data(), X1.data(), kk));
    std::fclose(f);
    write_bin(P(a.out, "ainv2_V1_equipe.f32"), X1t.data(), kk);

    // ---- V2 (organisation retenue) contre MATLAB et V1
    d.poison(); chain_v2(d, nullptr); CUDA_CHECK_KERNEL();
    auto dv = d2h(d.dinv, KU), T12 = d2h(d.T1, kk), T22 = d2h(d.T2, kk), X2 = d2h(d.Ainv2, kk);
    std::vector<double> rdv(KU); for (int i = 0; i < KU; ++i) rdv[i] = c.rDinv[i * KU + i];
    f = std::fopen(P(a.out, "v2_validation.csv").c_str(), "w");
    std::fprintf(f, "quantity,max_abs_error,relative_frobenius_error,status\n");
    std::printf("[V2] validation contre MATLAB et V1\n");
    row(f, "d = diag(D^-1) (vecteur 32) vs MATLAB", compare(dv.data(), rdv.data(), KU));
    row(f, "T1 = D^-1 E vs MATLAB", compare(T12.data(), c.rT1.data(), kk));
    row(f, "T2 = T1 D^-1 vs MATLAB", compare(T22.data(), c.rT2.data(), kk));
    row(f, "A^-1_(2) vs MATLAB", compare(X2.data(), c.rAinv2.data(), kk));
    row(f, "A^-1_(2) V2 vs V1", compare(X2.data(), X1.data(), kk));
    // alternative ligne par ligne
    d.poison(); chain_v2row(d, nullptr); CUDA_CHECK_KERNEL();
    auto X2r = d2h(d.Ainv2, kk);
    row(f, "A^-1_(2) V2 alternative 1 fil/ligne vs MATLAB", compare(X2r.data(), c.rAinv2.data(), kk));
    std::fclose(f);
    write_bin(P(a.out, "ainv2_V2.f32"), X2.data(), kk);

    // ---- V3 : F1 et F2 contre MATLAB et V2
    d.poison(); chain_v3f1(d, nullptr); CUDA_CHECK_KERNEL();
    auto X3a = d2h(d.Ainv2, kk);
    d.poison(); chain_v3f2(d, nullptr); CUDA_CHECK_KERNEL();
    auto X3 = d2h(d.Ainv2, kk);
    f = std::fopen(P(a.out, "v3_validation.csv").c_str(), "w");
    std::fprintf(f, "quantity,max_abs_error,relative_frobenius_error,status\n");
    std::printf("[V3] validation contre MATLAB et V2\n");
    row(f, "A^-1_(2) V3-F2 fusionne vs MATLAB", compare(X3.data(), c.rAinv2.data(), kk));
    row(f, "A^-1_(2) V3-F2 fusionne vs V2", compare(X3.data(), X2.data(), kk));
    row(f, "A^-1_(2) V3-F1 (Gram + NSE2) vs MATLAB", compare(X3a.data(), c.rAinv2.data(), kk));
    row(f, "A^-1_(2) V3-F1 vs V2", compare(X3a.data(), X2.data(), kk));
    std::fclose(f);
    write_bin(P(a.out, "ainv2_V3.f32"), X3.data(), kk);
    d.release();
}

// ---------------------------------------------------------------- mode time (V1..V3)
static void mode_time(const Args& a, const Ctx& c) {
    Dev d; d.alloc();
    CUDA_CHECK(cudaMemcpy(d.H, c.H.data(), sizeof(float) * NBS * KU, cudaMemcpyHostToDevice));
    float *hH = nullptr, *hX = nullptr;
    CUDA_CHECK(cudaMallocHost(&hH, sizeof(float) * NBS * KU)); CUDA_CHECK(cudaMallocHost(&hX, sizeof(float) * KU * KU));
    std::memcpy(hH, c.H.data(), sizeof(float) * NBS * KU);
    cudaEvent_t ev[8]; for (auto& e : ev) CUDA_CHECK(cudaEventCreate(&e));
    FILE* fs = std::fopen(P(a.out, "timing_all_versions.csv").c_str(), "w");
    std::fprintf(fs, "MP2_TOKEN,SEED,version,kernel_launches,stage,mean_us,sd_us,min_us,median_us,reps,validated\n");
    for (auto& v : versions()) {
        // validation prealable : on ne chronometre jamais une version invalide
        d.poison(); v.fn(d, nullptr); CUDA_CHECK_KERNEL();
        auto X = d2h(d.Ainv2, (size_t)KU * KU); ErrStat e = compare(X.data(), c.rAinv2.data(), (size_t)KU * KU);
        if (!e.pass) { std::printf("%s INVALIDE (relF=%.3e) : non chronometre\n", v.name, e.rel_f); continue; }
        const int ns = (int)v.stages.size();
        std::vector<std::vector<double>> st(ns); std::vector<double> chain, e2e;
        for (int w = 0; w < a.warm; ++w) v.fn(d, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        for (int r = 0; r < a.reps; ++r) {          // (1) etapes : evenements entre lancements
            v.fn(d, ev); CUDA_CHECK(cudaEventSynchronize(ev[ns]));
            for (int k = 0; k < ns; ++k) { float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1])); st[k].push_back(ms * 1000.0); }
        }
        for (int r = 0; r < a.reps; ++r) {          // (2) chaine GPU residente, sans evenements intermediaires
            CUDA_CHECK(cudaEventRecord(ev[6])); v.fn(d, nullptr); CUDA_CHECK(cudaEventRecord(ev[7]));
            CUDA_CHECK(cudaEventSynchronize(ev[7])); float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, ev[6], ev[7])); chain.push_back(ms * 1000.0);
        }
        for (int r = 0; r < a.reps; ++r) {          // (3) bout en bout : H2D(H) + chaine + D2H(A^-1_(2)), memoire verrouillee
            CUDA_CHECK(cudaEventRecord(ev[6]));
            CUDA_CHECK(cudaMemcpyAsync(d.H, hH, sizeof(float) * NBS * KU, cudaMemcpyHostToDevice));
            v.fn(d, nullptr);
            CUDA_CHECK(cudaMemcpyAsync(hX, d.Ainv2, sizeof(float) * KU * KU, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaEventRecord(ev[7])); CUDA_CHECK(cudaEventSynchronize(ev[7]));
            float ms; CUDA_CHECK(cudaEventElapsedTime(&ms, ev[6], ev[7])); e2e.push_back(ms * 1000.0);
        }
        auto out = [&](const std::string& stage, const std::vector<double>& x) {
            Stat s = stats(x);
            std::fprintf(fs, "%s,%u,%s,%d,%s,%.3f,%.3f,%.3f,%.3f,%d,PASS\n", c.token.c_str(), c.seed, v.name, ns, stage.c_str(), s.mean, s.sd, s.mn, s.med, s.n);
            std::printf("  %-26s %-28s moy=%8.3f us  med=%8.3f  min=%8.3f\n", v.name, stage.c_str(), s.mean, s.med, s.mn);
        };
        for (int k = 0; k < ns; ++k) out(v.stages[k], st[k]);
        out("CHAIN_kernels_only", chain);
        out("END_TO_END_H2D_chain_D2H", e2e);
    }
    std::fclose(fs);
    for (auto& e : ev) cudaEventDestroy(e);
    cudaFreeHost(hH); cudaFreeHost(hX); d.release();
}

// ---------------------------------------------------------------- V4 : lot, 1/2/4 streams
struct V4Bufs { float *hH = nullptr, *hOut = nullptr, *dH = nullptr, *dOut = nullptr; int B = 0; };
static V4Bufs v4_alloc(int B) {
    V4Bufs b; b.B = B;
    CUDA_CHECK(cudaMallocHost(&b.hH, sizeof(float) * (size_t)B * NBS * KU));
    CUDA_CHECK(cudaMallocHost(&b.hOut, sizeof(float) * (size_t)B * KU * KU));
    CUDA_CHECK(cudaMalloc(&b.dH, sizeof(float) * (size_t)B * NBS * KU));
    CUDA_CHECK(cudaMalloc(&b.dOut, sizeof(float) * (size_t)B * KU * KU));
    return b;
}
static void v4_free(V4Bufs& b) { cudaFreeHost(b.hH); cudaFreeHost(b.hOut); cudaFree(b.dH); cudaFree(b.dOut); }
static void v4_poison(V4Bufs& b) {   // tampons perimes rendus visibles : NaN cote hote ET device avant chaque essai
    std::memset(b.hOut, 0xFF, sizeof(float) * (size_t)b.B * KU * KU);
    CUDA_CHECK(cudaMemset(b.dOut, 0xFF, sizeof(float) * (size_t)b.B * KU * KU));
    CUDA_CHECK(cudaDeviceSynchronize());
}

static void mode_v4(const Args& a, const Ctx& c, bool sweep) {
    const int Bfile = c.B;
    auto Hb = read_bin<float>(P(a.data, "Hbatch.f32"), (size_t)Bfile * NBS * KU);
    auto Rb = read_bin<double>(P(a.data, "ref_Ainv2_batch.f64"), (size_t)Bfile * KU * KU);
    cudaStream_t st[4]; for (auto& s : st) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t start, stop, join[4];
    CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    for (auto& e : join) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    const int Ss[3] = {1, 2, 4};
    const size_t hE = (size_t)NBS * KU, oE = (size_t)KU * KU;

    if (!sweep) {
        V4Bufs b = v4_alloc(Bfile);
        std::memcpy(b.hH, Hb.data(), sizeof(float) * Hb.size());
        FILE* fv = std::fopen(P(a.out, "v4_batch_validation.csv").c_str(), "w");
        std::fprintf(fv, "case_id,stream_configuration,max_abs_error,relative_frobenius_error,status\n");
        FILE* ft = std::fopen(P(a.out, "v4_throughput_summary.csv").c_str(), "w");
        std::fprintf(ft, "streams,batch_size,total_time_ms,throughput_cases_per_s,max_error,status\n");
        FILE* fg = std::fopen(P(a.out, "v4_granularity_comparison.csv").c_str(), "w");
        std::fprintf(fg, "MP2_TOKEN,SEED,granularity,streams,batch_size,mean_ms,sd_ms,min_ms,median_ms,reps,throughput_cases_per_s_mean,max_abs_error,max_rel_frobenius_error,all_cases_pass\n");
        for (int gi = 0; gi < 2; ++gi) {
            const bool chunk = (gi == 1);
            const char* gname = chunk ? "CHUNK" : "JOB";
            if (a.gran != "all" && a.gran != (chunk ? "chunk" : "job")) continue;
            for (int S : Ss) {
                if (a.streams > 0 && S != a.streams) continue;
                // 1) validation de TOUTES les instances pour cette configuration
                v4_poison(b);
                v4_run_once(b.hH, b.hOut, b.dH, b.dOut, Bfile, S, chunk, st, start, stop, join);
                double maxAbs = 0, maxRel = 0; bool all = true;
                for (int r = 0; r < Bfile; ++r) {
                    ErrStat e = compare(b.hOut + r * oE, Rb.data() + r * oE, oE);
                    maxAbs = std::max(maxAbs, e.max_abs); maxRel = std::max(maxRel, e.rel_f); all = all && e.pass;
                    if (!chunk) std::fprintf(fv, "%d,%d_stream%s,%.6e,%.6e,%s\n", r + 1, S, S > 1 ? "s" : "", e.max_abs, e.rel_f, ps(e.pass));
                }
                if (!chunk) {
                    char fn[64]; std::snprintf(fn, sizeof fn, "ainv2_V4_s%d_r1.f32", S);
                    write_bin(P(a.out, fn), b.hOut, oE);                       // instance r = 1 = realisation figee
                }
                // 2) chronometrage (uniquement si la configuration est valide)
                std::vector<double> t;
                if (all) {
                    for (int w = 0; w < std::min(a.warm, 3); ++w) v4_run_once(b.hH, b.hOut, b.dH, b.dOut, Bfile, S, chunk, st, start, stop, join);
                    for (int r = 0; r < a.reps; ++r) t.push_back(v4_run_once(b.hH, b.hOut, b.dH, b.dOut, Bfile, S, chunk, st, start, stop, join));
                }
                Stat s = stats(t);
                const double thr = all ? Bfile / (s.mean / 1000.0) : 0.0;
                std::printf("[V4 %-5s] S=%d B=%d : %s  T=%.4f ms (sd %.4f, min %.4f)  Theta=%.0f instances/s  maxRel=%.2e\n",
                            gname, S, Bfile, ps(all), s.mean, s.sd, s.mn, thr, maxRel);
                std::fprintf(fg, "%s,%u,%s,%d,%d,%.5f,%.5f,%.5f,%.5f,%d,%.1f,%.6e,%.6e,%s\n", c.token.c_str(), c.seed, gname, S, Bfile,
                             s.mean, s.sd, s.mn, s.med, s.n, thr, maxAbs, maxRel, ps(all));
                if (!chunk) {
                    std::fprintf(ft, "%d,%d,%.5f,%.1f,%.6e,%s\n", S, Bfile, s.mean, thr, maxAbs, ps(all));
                    char fn[64]; std::snprintf(fn, sizeof fn, "v4_%dstream.csv", S);
                    FILE* fr = std::fopen(P(a.out, fn).c_str(), "w");
                    std::fprintf(fr, "MP2_TOKEN,SEED,granularity,streams,batch_size,repetition,total_time_ms,throughput_cases_per_s\n");
                    for (size_t i = 0; i < t.size(); ++i) std::fprintf(fr, "%s,%u,JOB,%d,%d,%zu,%.5f,%.1f\n", c.token.c_str(), c.seed, S, Bfile, i + 1, t[i], Bfile / (t[i] / 1000.0));
                    std::fclose(fr);
                }
            }
        }
        std::fclose(fv); std::fclose(ft); std::fclose(fg);
        v4_free(b);
    } else {
        // Sensibilite a la taille du lot : B instances construites en reprenant cycliquement les Bfile instances MATLAB
        FILE* fw = std::fopen(P(a.out, "v4_batch_size_sweep.csv").c_str(), "w");
        std::fprintf(fw, "MP2_TOKEN,SEED,granularity,streams,batch_size,mean_ms,sd_ms,min_ms,reps,throughput_cases_per_s,us_per_case,all_cases_pass\n");
        const int Bs[6] = {1, 8, 32, 128, 512, 2048};
        for (int B : Bs) {
            V4Bufs b = v4_alloc(B);
            for (int r = 0; r < B; ++r) std::memcpy(b.hH + r * hE, Hb.data() + (size_t)(r % Bfile) * hE, sizeof(float) * hE);
            for (int gi = 0; gi < 2; ++gi) for (int S : Ss) {
                const bool chunk = (gi == 1);
                if (S > B) continue;
                v4_poison(b);
                v4_run_once(b.hH, b.hOut, b.dH, b.dOut, B, S, chunk, st, start, stop, join);
                bool all = true;
                for (int r = 0; r < B; ++r) all = all && compare(b.hOut + r * oE, Rb.data() + (size_t)(r % Bfile) * oE, oE).pass;
                std::vector<double> t;
                if (all) {
                    for (int w = 0; w < 3; ++w) v4_run_once(b.hH, b.hOut, b.dH, b.dOut, B, S, chunk, st, start, stop, join);
                    const int reps = B >= 512 ? 10 : 30;
                    for (int r = 0; r < reps; ++r) t.push_back(v4_run_once(b.hH, b.hOut, b.dH, b.dOut, B, S, chunk, st, start, stop, join));
                }
                Stat s = stats(t);
                std::fprintf(fw, "%s,%u,%s,%d,%d,%.5f,%.5f,%.5f,%d,%.1f,%.4f,%s\n", c.token.c_str(), c.seed, chunk ? "CHUNK" : "JOB", S, B,
                             s.mean, s.sd, s.mn, s.n, all ? B / (s.mean / 1000.0) : 0.0, all ? s.mean * 1000.0 / B : 0.0, ps(all));
                std::printf("[sweep %-5s] B=%5d S=%d : %s T=%.4f ms  %.3f us/instance\n", chunk ? "CHUNK" : "JOB", B, S, ps(all), s.mean, s.mean * 1000.0 / B);
            }
            v4_free(b);
        }
        std::fclose(fw);
    }
    for (auto& s : st) cudaStreamDestroy(s);
    cudaEventDestroy(start); cudaEventDestroy(stop); for (auto& e : join) cudaEventDestroy(e);
}

// ---------------------------------------------------------------- mode profile (une execution, pour Nsight Compute)
static void mode_profile(const Args& a, const Ctx& c) {
    if (a.version == "v4") {
        auto Hb = read_bin<float>(P(a.data, "Hbatch.f32"), (size_t)c.B * NBS * KU);
        float *dH, *dO; CUDA_CHECK(cudaMalloc(&dH, Hb.size() * sizeof(float))); CUDA_CHECK(cudaMalloc(&dO, (size_t)c.B * KU * KU * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dH, Hb.data(), Hb.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_v3_fused(dH, dO, c.B); CUDA_CHECK_KERNEL();
        cudaFree(dH); cudaFree(dO); return;
    }
    Dev d; d.alloc(); CUDA_CHECK(cudaMemcpy(d.H, c.H.data(), sizeof(float) * NBS * KU, cudaMemcpyHostToDevice));
    if (a.version == "v1") chain_v1(d, nullptr); else if (a.version == "v1t") chain_v1t(d, nullptr); else if (a.version == "v2") chain_v2(d, nullptr);
    else if (a.version == "v2row") chain_v2row(d, nullptr); else if (a.version == "v3f1") chain_v3f1(d, nullptr); else chain_v3f2(d, nullptr);
    CUDA_CHECK_KERNEL();
    auto X = d2h(d.Ainv2, (size_t)KU * KU); ErrStat e = compare(X.data(), c.rAinv2.data(), (size_t)KU * KU);
    std::printf("profile %s : relF=%.3e %s\n", a.version.c_str(), e.rel_f, ps(e.pass));
    d.release();
}

int main(int argc, char** argv) {
    try {
        Args a = parse(argc, argv);
        if (a.mode == "query") { mode_query(); return 0; }
        Ctx c = load(a);
        if (a.mode == "validate") mode_validate(a, c);
        else if (a.mode == "time") mode_time(a, c);
        else if (a.mode == "v4") mode_v4(a, c, false);
        else if (a.mode == "v4sweep") mode_v4(a, c, true);
        else if (a.mode == "profile") mode_profile(a, c);
        else { std::fprintf(stderr, "mode inconnu\n"); return 1; }
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "ERREUR : %s\n", e.what()); return 1; }
}

