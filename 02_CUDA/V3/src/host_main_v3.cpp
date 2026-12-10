// GEI1084 - Mini-projet 2 - V2
// Hote unique executant les trois chaines sous un protocole de mesure identique :
//
//   V1   chaine generique du Lab 6      : 2 GEMM complets
//   V2A  mise a l'echelle diagonale     : D^-1 reste une matrice N x N
//   V2B  mise a l'echelle diagonale     : D^-1 reduite a un vecteur de N flottants
//
// Executer les trois dans le meme processus est ce qui rend la comparaison V1/V2
// valide (V2.6) : memes donnees, meme GPU, meme etat de frequences, meme nombre
// d'echauffements et de repetitions.

#define NOMINMAX

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "cuda_helpers.h"
#include "MP2_identity.h"
#include "NSE_V1.h"
#include "NSE_V2.h"

cudaError_t launch_nse2_fused(
    const float* d_dinv,
    const float* d_E,
    float* d_Ainv2,
    int N);

using namespace std;

static const double TOLERANCE = 1e-6;   // tolerance absolue, identique a V1
static const int    WARMUP    = 5;
static const int    REPEAT    = 50;

// Identite figee de l'equipe, etablie a la section 3 du rapport et consignee
// dans 05_Reproducibility/MP2_identity.txt. C'est elle qui fait foi pour toutes
// les preuves remises. Le code permanent complet n'apparait nulle part.
static const char* MP2_TEAM_TOKEN = "MP2-CAC3D96B";
static const unsigned MP2_TEAM_SEED = 1906604014u;
static const char* MP2_TEAM = "05";

// ===========================================================================
// Lecture des references MATLAB (FP64, column-major) et conversion row-major
// ===========================================================================

static vector<double> readMatrix(const string& name, int rows, int cols)
{
    const string path = "ref/" + name;

    ifstream hdr(path + ".hdr");
    if (!hdr) throw runtime_error("Impossible d'ouvrir " + path + ".hdr");

    const string expected = "name=" + name +
                            " rows=" + to_string(rows) +
                            " cols=" + to_string(cols) +
                            " type=double order=column-major";

    string metadata;
    getline(hdr, metadata);
    if (!metadata.empty() && metadata.back() == '\r') metadata.pop_back();
    if (metadata != expected) throw runtime_error("Format HDR invalide : " + name);
    hdr.close();

    ifstream file(path + ".bin", ios::binary | ios::ate);
    if (!file) throw runtime_error("Impossible d'ouvrir " + path + ".bin");

    const size_t elements = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    const size_t bytes = elements * sizeof(double);

    if (file.tellg() != static_cast<streamoff>(bytes))
        throw runtime_error("Taille incorrecte : " + name);

    file.seekg(0, ios::beg);
    vector<double> columnMajor(elements);
    file.read(reinterpret_cast<char*>(columnMajor.data()), bytes);
    if (!file) throw runtime_error("Erreur de lecture : " + name);
    file.close();

    vector<double> rowMajor(elements);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j) {
            const double v = columnMajor[static_cast<size_t>(j) * rows + i];
            if (!std::isfinite(v)) throw runtime_error("Valeur non finie : " + name);
            rowMajor[static_cast<size_t>(i) * cols + j] = v;
        }

    cout << "  " << name << ".bin : OK (" << rows << " x " << cols << ")" << endl;
    return rowMajor;
}

// La sentinelle 4x3 verifie qu'aucune transposition silencieuse ne s'est glissee
// dans l'echange MATLAB/CUDA.
static void checkSentinel()
{
    const vector<double> S = readMatrix("sentinelle", 4, 3);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 3; ++j) {
            const double expected = 100.0 * (i + 1) + (j + 1);
            if (S[static_cast<size_t>(i) * 3 + j] != expected)
                throw runtime_error("Erreur d'indexage MATLAB/CUDA");
        }
    cout << "  SENTINELLE : PASS" << endl;
}

// ===========================================================================
// Metriques de validation
// ===========================================================================

struct ErrorMetrics {
    double maxAbs;
    double relFrob;
};

static ErrorMetrics compareToReference(const vector<float>& gpu,
                                       const vector<double>& ref,
                                       const string& name)
{
    if (gpu.size() != ref.size()) throw runtime_error("Tailles incompatibles : " + name);

    double maxAbs = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (!std::isfinite(gpu[i])) throw runtime_error("Resultat GPU non fini : " + name);
        const double d = static_cast<double>(gpu[i]) - ref[i];
        maxAbs = std::max(maxAbs, std::fabs(d));
        num += d * d;
        den += ref[i] * ref[i];
    }
    ErrorMetrics m;
    m.maxAbs = maxAbs;
    m.relFrob = (den > 0.0) ? std::sqrt(num / den) : 0.0;
    return m;
}

static ErrorMetrics compareToV1(const vector<float>& a, const vector<float>& b,
                                const string& name)
{
    vector<double> bd(b.begin(), b.end());
    return compareToReference(a, bd, name);
}

static bool emit(ofstream& csv, const string& quantity, const ErrorMetrics& m)
{
    const bool ok = (m.maxAbs <= TOLERANCE);
    csv << quantity << ","
        << scientific << setprecision(6) << m.maxAbs << ","
        << scientific << setprecision(6) << m.relFrob << ","
        << (ok ? "PASS" : "FAIL") << "\n";

    cout << "  " << left << setw(22) << quantity
         << "  E_max = " << scientific << setprecision(3) << m.maxAbs
         << "   E_rel,F = " << scientific << setprecision(3) << m.relFrob
         << "   " << (ok ? "PASS" : "FAIL") << endl;
    return ok;
}

// ===========================================================================
// Buffers GPU et chaines
// ===========================================================================

struct Buffers {
    float* d_D     = nullptr;   // matrice N x N, diagonale de A
    float* d_E     = nullptr;   // matrice N x N, hors diagonale de A
    float* d_Dinv  = nullptr;   // matrice N x N (organisations V1 et V2A)
    float* d_dinv  = nullptr;   // vecteur N     (organisation V2B)
    float* d_T1    = nullptr;
    float* d_T2    = nullptr;
    float* d_Ainv2 = nullptr;
};

enum Chain { CHAIN_V1 = 0, CHAIN_V2A = 1, CHAIN_V2B = 2 };

static const char* chainName(Chain c)
{
    if (c == CHAIN_V1)  return "V1";
    if (c == CHAIN_V2A) return "V2A";
    return "V2B";
}

// Lance les quatre etapes de la chaine demandee, en enregistrant un evenement
// entre chacune. ev[0] est pose avant la premiere etape.
static void runChain(Chain c, const Buffers& b, int N, cudaEvent_t* ev)
{
    CUDA_CHECK(cudaEventRecord(ev[0]));

    if (c == CHAIN_V1) {
        launch_inverse_diagonal(b.d_D, b.d_Dinv, N);
        CUDA_CHECK(cudaEventRecord(ev[1]));
        launch_k1_element(b.d_Dinv, b.d_E, b.d_T1, N);
        CUDA_CHECK(cudaEventRecord(ev[2]));
        launch_k1_element(b.d_T1, b.d_Dinv, b.d_T2, N);
        CUDA_CHECK(cudaEventRecord(ev[3]));
        launch_subtract(b.d_Dinv, b.d_T2, b.d_Ainv2, N);
        CUDA_CHECK(cudaEventRecord(ev[4]));
    }
    else if (c == CHAIN_V2A) {
        launch_inverse_diagonal(b.d_D, b.d_Dinv, N);
        CUDA_CHECK(cudaEventRecord(ev[1]));
        launch_scale_rows_by_diag(b.d_Dinv, b.d_E, b.d_T1, N);
        CUDA_CHECK(cudaEventRecord(ev[2]));
        launch_scale_cols_by_diag(b.d_T1, b.d_Dinv, b.d_T2, N);
        CUDA_CHECK(cudaEventRecord(ev[3]));
        launch_subtract(b.d_Dinv, b.d_T2, b.d_Ainv2, N);
        CUDA_CHECK(cudaEventRecord(ev[4]));
    }
    else {
        launch_inverse_diagonal_vector(b.d_D, b.d_dinv, N);
        CUDA_CHECK(cudaEventRecord(ev[1]));
        launch_scale_rows_by_vec(b.d_dinv, b.d_E, b.d_T1, N);
        CUDA_CHECK(cudaEventRecord(ev[2]));
        launch_scale_cols_by_vec(b.d_T1, b.d_dinv, b.d_T2, N);
        CUDA_CHECK(cudaEventRecord(ev[3]));
        launch_ainv2_from_vec(b.d_dinv, b.d_T2, b.d_Ainv2, N);
        CUDA_CHECK(cudaEventRecord(ev[4]));
    }
}

// ===========================================================================
// Chronometrage
// ===========================================================================
//
// Deux mesures distinctes, parce qu'elles ne repondent pas a la meme question.
//
// Mesure 1, "chaine enchainee" : un seul couple d'evenements autour de R
//   executions consecutives de la chaine, sans evenement intermediaire. Les
//   lancements se recouvrent comme en service reel. C'est la mesure a publier.
//
// Mesure 2, "decomposition par etape" : un evenement entre chaque noyau. Elle
//   seule permet de voir quel noyau coute quoi, mais a K = 32 un evenement
//   intermediaire vide la file et chaque etape mesuree inclut la latence de
//   lancement. C'est un diagnostic, pas une mesure de performance.
//
// Les trois chaines sont de plus mesurees EN ALTERNANCE a chaque repetition,
// et non l'une apres l'autre. Une mesure sequentielle penalisait la premiere
// chaine mesuree : le meme noyau d'inversion diagonale donnait 20,6 us en V1
// et 11,4 us en V2A, soit un facteur 1,8 purement artefactuel du a la montee
// en frequence du GPU. L'alternance annule cette derive.

struct StageStats {
    vector<double> k1, k2, k3, k4;
};

static double mean(const vector<double>& v)
{
    return v.empty() ? 0.0 : accumulate(v.begin(), v.end(), 0.0) / v.size();
}

// Les quatre lancements, sans aucun evenement intermediaire.
static void runChainNoEvents(Chain c, const Buffers& b, int N)
{
    if (c == CHAIN_V1) {
        launch_inverse_diagonal(b.d_D, b.d_Dinv, N);
        launch_k1_element(b.d_Dinv, b.d_E, b.d_T1, N);
        launch_k1_element(b.d_T1, b.d_Dinv, b.d_T2, N);
        launch_subtract(b.d_Dinv, b.d_T2, b.d_Ainv2, N);
    }
    else if (c == CHAIN_V2A) {
        launch_inverse_diagonal(b.d_D, b.d_Dinv, N);
        launch_scale_rows_by_diag(b.d_Dinv, b.d_E, b.d_T1, N);
        launch_scale_cols_by_diag(b.d_T1, b.d_Dinv, b.d_T2, N);
        launch_subtract(b.d_Dinv, b.d_T2, b.d_Ainv2, N);
    }
    else {
        launch_inverse_diagonal_vector(b.d_D, b.d_dinv, N);
        launch_scale_rows_by_vec(b.d_dinv, b.d_E, b.d_T1, N);
        launch_scale_cols_by_vec(b.d_T1, b.d_dinv, b.d_T2, N);
        launch_ainv2_from_vec(b.d_dinv, b.d_T2, b.d_Ainv2, N);
    }
}

// Charge soutenue avant toute mesure : porte le GPU en regime de frequences.
// Les echauffements par chaine couvrent le chargement des modules et les
// caches, pas la montee en frequence depuis l'etat de repos.
static void stabilizeClocks(const Buffers& b, int N)
{
    for (int i = 0; i < 4000; ++i) runChainNoEvents(CHAIN_V1, b, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK_LAUNCH();
}

// Mesure 1 : temps moyen d'une execution de chaine, lancements enchaines.
static double timeChainPipelined(Chain c, const Buffers& b, int N, int reps)
{
    cudaEvent_t beg, end;
    CUDA_CHECK(cudaEventCreate(&beg));
    CUDA_CHECK(cudaEventCreate(&end));

    for (int i = 0; i < 50; ++i) runChainNoEvents(c, b, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(beg));
    for (int i = 0; i < reps; ++i) runChainNoEvents(c, b, N);
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, beg, end));
    CUDA_CHECK(cudaEventDestroy(beg));
    CUDA_CHECK(cudaEventDestroy(end));

    return static_cast<double>(ms) * 1000.0 / reps;   // microsecondes par chaine
}

// Mesure 2 : decomposition par etape, les trois chaines en alternance.
static void benchmarkStagesInterleaved(const Buffers& b, int N,
                                       StageStats out[3], ofstream& csv)
{
    cudaEvent_t ev[5];
    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));

    const Chain chains[3] = { CHAIN_V1, CHAIN_V2A, CHAIN_V2B };

    for (int r = 0; r < WARMUP + REPEAT; ++r) {
        for (int ci = 0; ci < 3; ++ci) {
            runChain(chains[ci], b, N, ev);
            CUDA_CHECK(cudaEventSynchronize(ev[4]));

            if (r < WARMUP) continue;

            float t[4] = { 0.f, 0.f, 0.f, 0.f };
            for (int st = 0; st < 4; ++st)
                CUDA_CHECK(cudaEventElapsedTime(&t[st], ev[st], ev[st + 1]));

            out[ci].k1.push_back(t[0] * 1000.0);
            out[ci].k2.push_back(t[1] * 1000.0);
            out[ci].k3.push_back(t[2] * 1000.0);
            out[ci].k4.push_back(t[3] * 1000.0);

            csv << chainName(chains[ci]) << "," << (r - WARMUP + 1) << ","
                << fixed << setprecision(4)
                << t[0] * 1000.0 << "," << t[1] * 1000.0 << ","
                << t[2] * 1000.0 << "," << t[3] * 1000.0 << ","
                << (t[0] + t[1] + t[2] + t[3]) * 1000.0 << "\n";
        }
    }

    for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaEventDestroy(ev[i]));
}

// ===========================================================================
// Export du resultat CUDA vers MATLAB (FP64, column-major)
// ===========================================================================

static void exportMatrix(const string& name, const vector<float>& m, int N)
{
    ofstream file(name + ".bin", ios::binary);
    if (!file) throw runtime_error("Erreur creation " + name + ".bin");

    for (int j = 0; j < N; ++j)
        for (int i = 0; i < N; ++i) {
            const double v = static_cast<double>(m[static_cast<size_t>(i) * N + j]);
            file.write(reinterpret_cast<const char*>(&v), sizeof(double));
        }
    file.close();

    ofstream hdr(name + ".hdr");
    if (!hdr) throw runtime_error("Erreur creation " + name + ".hdr");
    hdr << "name=" << name << " rows=" << N << " cols=" << N
        << " type=double order=column-major\n";
    hdr.close();

    cout << "  " << name << ".bin : exporte" << endl;
}

// ===========================================================================

int main(int argc, char** argv)
{
    try {
        // Mode "validate" : validation seule, sans chronometrage.
        // C'est ce mode qu'il faut passer a compute-sanitizer et a Nsight Compute :
        // les outils verifient la CORRECTION, pas la performance, et instrumenter
        // les dizaines de milliers de lancements de la phase de mesure prendrait
        // des heures pour aucune information supplementaire.
        const bool doTiming = !(argc > 1 && string(argv[1]) == "validate");

        const int N = 32;
        const size_t elements = static_cast<size_t>(N) * N;
        const size_t bytes = elements * sizeof(float);

        // Bandeau aligne sur celui de V1 (host_main.cpp, branche V1) afin que les
        // deux sorties se lisent cote a cote : meme largeur, memes champs.
        cout << "====================================\n";
        cout << "GEI1084 - MINI PROJET II\n";
        cout << "CUDA V2 - NSE2 STRUCTURE DIAGONALE\n";
        cout << "TEAM = " << MP2_TEAM << "\n";
        cout << "MP2_TOKEN = " << MP2_TEAM_TOKEN << "\n";
        cout << "SEED = " << MP2_TEAM_SEED << "\n";
        cout << "MODE = " << (doTiming ? "VALIDATION MATLAB + CHRONOMETRAGE"
                                       : "VALIDATION MATLAB") << "\n";
        cout << "====================================\n";

        // -------------------------------------------------------------------
        cout << "\n[1] Reference MATLAB figee\n";
        checkSentinel();

        const vector<double> A        = readMatrix("A", N, N);
        const vector<double> ref_Dinv = readMatrix("Dinv", N, N);
        const vector<double> ref_T1   = readMatrix("T1", N, N);
        const vector<double> ref_T2   = readMatrix("T2", N, N);
        const vector<double> ref_Ainv2= readMatrix("Ainv2", N, N);

        // -------------------------------------------------------------------
        cout << "\n[2] Decomposition A = D + E\n";

        vector<float> D(elements, 0.0f), E(elements, 0.0f);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                const size_t idx = static_cast<size_t>(i) * N + j;
                if (i == j) D[idx] = static_cast<float>(A[idx]);
                else        E[idx] = static_cast<float>(A[idx]);
            }
        for (int i = 0; i < N; ++i) {
            const float v = D[static_cast<size_t>(i) * N + i];
            if (!std::isfinite(v) || v <= 0.0f) throw runtime_error("Diagonale de D invalide");
        }
        cout << "  OK\n";

        // -------------------------------------------------------------------
        cout << "\n[3] Allocation GPU\n";

        Buffers b;
        CUDA_CHECK(cudaMalloc((void**)&b.d_D,     bytes));
        CUDA_CHECK(cudaMalloc((void**)&b.d_E,     bytes));
        CUDA_CHECK(cudaMalloc((void**)&b.d_Dinv,  bytes));
        CUDA_CHECK(cudaMalloc((void**)&b.d_T1,    bytes));
        CUDA_CHECK(cudaMalloc((void**)&b.d_T2,    bytes));
        CUDA_CHECK(cudaMalloc((void**)&b.d_Ainv2, bytes));
        CUDA_CHECK(cudaMalloc((void**)&b.d_dinv,  static_cast<size_t>(N) * sizeof(float)));
        cout << "  Matrices N x N : 4096 octets chacune\n";
        cout << "  Vecteur dinv   : " << N * sizeof(float) << " octets\n";

        CUDA_CHECK(cudaMemcpy(b.d_D, D.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.d_E, E.data(), bytes, cudaMemcpyHostToDevice));

        // -------------------------------------------------------------------
        cout << "\n[4] Execution des trois chaines\n";

        vector<float> Dinv_V1(elements),  T1_V1(elements),  T2_V1(elements),  Ainv2_V1(elements);
        vector<float> Dinv_V2A(elements), T1_V2A(elements), T2_V2A(elements), Ainv2_V2A(elements);
        vector<float> dinvVec_V2B(N),     T1_V2B(elements), T2_V2B(elements), Ainv2_V2B(elements);

        cudaEvent_t ev[5];
        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaEventCreate(&ev[i]));

        runChain(CHAIN_V1, b, N, ev);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(Dinv_V1.data(),  b.d_Dinv,  bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(T1_V1.data(),    b.d_T1,    bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(T2_V1.data(),    b.d_T2,    bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(Ainv2_V1.data(), b.d_Ainv2, bytes, cudaMemcpyDeviceToHost));
        cout << "  V1  : 4 noyaux, chaine generique\n";

        runChain(CHAIN_V2A, b, N, ev);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(Dinv_V2A.data(),  b.d_Dinv,  bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(T1_V2A.data(),    b.d_T1,    bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(T2_V2A.data(),    b.d_T2,    bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(Ainv2_V2A.data(), b.d_Ainv2, bytes, cudaMemcpyDeviceToHost));
        cout << "  V2A : 4 noyaux, D^-1 matrice\n";

        runChain(CHAIN_V2B, b, N, ev);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(dinvVec_V2B.data(),  b.d_dinv,  static_cast<size_t>(N) * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(T1_V2B.data(),    b.d_T1,    bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(T2_V2B.data(),    b.d_T2,    bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(Ainv2_V2B.data(), b.d_Ainv2, bytes, cudaMemcpyDeviceToHost));
        cout << "  V2B : 4 noyaux, D^-1 vecteur\n";

	// V3 : calcul de la diagonale inverse, puis calcul fusionné.
	vector<float> Ainv2_V3(elements);

	launch_inverse_diagonal_vector(b.d_D, b.d_dinv, N);
	CUDA_CHECK(launch_nse2_fused(b.d_dinv, b.d_E, b.d_Ainv2, N));

	CUDA_CHECK(cudaMemcpy(Ainv2_V3.data(), b.d_Ainv2, bytes,
                      cudaMemcpyDeviceToHost));

	cout << "  V3 : 2 noyaux, T1 et T2 calcules localement\n";


        for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaEventDestroy(ev[i]));

        // Reconstruction de D^-1 matrice a partir du vecteur, pour la comparaison.
        vector<float> Dinv_V2B(elements, 0.0f);
        for (int i = 0; i < N; ++i) Dinv_V2B[static_cast<size_t>(i) * N + i] = dinvVec_V2B[i];

        // -------------------------------------------------------------------
        cout << "\n[5] Validation (tolerance absolue " << scientific << setprecision(1)
             << TOLERANCE << ")\n";

        ofstream vcsv("v2_validation.csv");
        if (!vcsv) throw runtime_error("Impossible de creer v2_validation.csv");
        vcsv << "quantity,max_abs_error,relative_frobenius_error,status\n";

        bool ok = true;

        cout << "\n  -- V2A contre MATLAB --\n";
        ok &= emit(vcsv, "V2A_Dinv_vs_MATLAB",  compareToReference(Dinv_V2A,  ref_Dinv,  "Dinv"));
        ok &= emit(vcsv, "V2A_T1_vs_MATLAB",    compareToReference(T1_V2A,    ref_T1,    "T1"));
        ok &= emit(vcsv, "V2A_T2_vs_MATLAB",    compareToReference(T2_V2A,    ref_T2,    "T2"));
        ok &= emit(vcsv, "V2A_Ainv2_vs_MATLAB", compareToReference(Ainv2_V2A, ref_Ainv2, "Ainv2"));

        cout << "\n  -- V2B contre MATLAB --\n";
        ok &= emit(vcsv, "V2B_Dinv_vs_MATLAB",  compareToReference(Dinv_V2B,  ref_Dinv,  "Dinv"));
        ok &= emit(vcsv, "V2B_T1_vs_MATLAB",    compareToReference(T1_V2B,    ref_T1,    "T1"));
        ok &= emit(vcsv, "V2B_T2_vs_MATLAB",    compareToReference(T2_V2B,    ref_T2,    "T2"));
        ok &= emit(vcsv, "V2B_Ainv2_vs_MATLAB", compareToReference(Ainv2_V2B, ref_Ainv2, "Ainv2"));

        cout << "\n  -- V2A contre V1 (doit etre exactement nul) --\n";
        ok &= emit(vcsv, "V2A_Dinv_vs_V1",  compareToV1(Dinv_V2A,  Dinv_V1,  "Dinv"));
        ok &= emit(vcsv, "V2A_T1_vs_V1",    compareToV1(T1_V2A,    T1_V1,    "T1"));
        ok &= emit(vcsv, "V2A_T2_vs_V1",    compareToV1(T2_V2A,    T2_V1,    "T2"));
        ok &= emit(vcsv, "V2A_Ainv2_vs_V1", compareToV1(Ainv2_V2A, Ainv2_V1, "Ainv2"));

        cout << "\n  -- V2B contre V1 --\n";
        ok &= emit(vcsv, "V2B_Dinv_vs_V1",  compareToV1(Dinv_V2B,  Dinv_V1,  "Dinv"));
        ok &= emit(vcsv, "V2B_T1_vs_V1",    compareToV1(T1_V2B,    T1_V1,    "T1"));
        ok &= emit(vcsv, "V2B_T2_vs_V1",    compareToV1(T2_V2B,    T2_V1,    "T2"));
        ok &= emit(vcsv, "V2B_Ainv2_vs_V1", compareToV1(Ainv2_V2B, Ainv2_V1, "Ainv2"));
	
	cout << "\n  -- V3 contre MATLAB et V2B --\n";

ofstream v3csv("v3_validation.csv");
if (!v3csv) {
    throw runtime_error("Impossible de creer v3_validation.csv");
}

v3csv << "quantity,max_abs_error,relative_frobenius_error,status\n";

const bool v3MatlabOk = emit(
    v3csv, "V3_Ainv2_vs_MATLAB",
    compareToReference(Ainv2_V3, ref_Ainv2, "Ainv2"));

const bool v3V2Ok = emit(
    v3csv, "V3_Ainv2_vs_V2B",
    compareToV1(Ainv2_V3, Ainv2_V2B, "Ainv2"));

v3csv.close();

cout << "\nVALIDATION V3 : "
     << ((v3MatlabOk && v3V2Ok) ? "PASS" : "FAIL") << "\n";
cout << "v3_validation.csv : ecrit\n";

        if (doTiming && v3MatlabOk && v3V2Ok) {
            const int warmups = 20;
            const int repetitions = 200;

            const auto runV2B = [&]() {
                runChainNoEvents(CHAIN_V2B, b, N);
            };
            const auto runV3 = [&]() {
                launch_inverse_diagonal_vector(b.d_D, b.d_dinv, N);
                CUDA_CHECK(launch_nse2_fused(b.d_dinv, b.d_E, b.d_Ainv2, N));
            };

            cudaEvent_t start, stop;
            CUDA_CHECK(cudaEventCreate(&start));
            CUDA_CHECK(cudaEventCreate(&stop));

            const auto collectChainUs = [&](const auto& run) {
                for (int i = 0; i < warmups; ++i) {
                    run();
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                vector<double> samples;
                samples.reserve(repetitions);
                for (int i = 0; i < repetitions; ++i) {
                    CUDA_CHECK(cudaEventRecord(start));
                    run();
                    CUDA_CHECK(cudaEventRecord(stop));
                    CUDA_CHECK(cudaEventSynchronize(stop));

                    float elapsedMs = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, start, stop));
                    samples.push_back(1000.0 * elapsedMs);
                }
                return samples;
            };

            const auto v2bSamples = collectChainUs(runV2B);
            const auto v3Samples = collectChainUs(runV3);

            CUDA_CHECK(cudaEventDestroy(start));
            CUDA_CHECK(cudaEventDestroy(stop));

            ofstream timingV3("v3_timing.csv");
            if (!timingV3) {
                throw runtime_error("Impossible de creer v3_timing.csv");
            }

            timingV3 << fixed << setprecision(6);
            timingV3 << "chain,kernel_launches,stage,mean_us,sd_us,min_us,median_us,warmups,reps,validated\n";

            const auto writeStats = [&](const char* chain, int kernels,
                                        vector<double> samples) {
                const double average = mean(samples);
                double squaredDeviationSum = 0.0;
                for (const double sample : samples) {
                    const double deviation = sample - average;
                    squaredDeviationSum += deviation * deviation;
                }
                const double sd = sqrt(squaredDeviationSum / (samples.size() - 1));

                sort(samples.begin(), samples.end());
                const size_t mid = samples.size() / 2;
                const double median = (samples[mid - 1] + samples[mid]) / 2.0;

                timingV3 << chain << ',' << kernels << ",CHAIN_kernels_only,"
                         << average << ',' << sd << ',' << samples.front() << ','
                         << median << ',' << warmups << ',' << samples.size()
                         << ",PASS\n";
                return median;
            };

            const double v2bMedian = writeStats("V2B", 4, v2bSamples);
            const double v3Median = writeStats("V3", 2, v3Samples);
            timingV3.close();
            if (!timingV3) {
                throw runtime_error("Impossible de terminer l'ecriture de v3_timing.csv");
            }

            cout << "\n-- Chronometrage V2B et V3 (20/200) --\n";
            cout << fixed << setprecision(3);
            cout << "V2B : " << v2bMedian << " us (mediane)\n";
            cout << "V3  : " << v3Median << " us (mediane)\n";
            if (v3Median > 0.0) {
                cout << "Gain V2B/V3 : " << v2bMedian / v3Median << "x\n";
            }
            cout << "v3_timing.csv : ecrit\n";
        }

        vcsv.close();
        cout << "\n  Critere : E_max <= " << scientific << setprecision(1) << TOLERANCE
             << " (tolerance absolue, identique a V1 pour que la comparaison soit\n"
             << "  directe). Les erreurs observees contre MATLAB sont de l'ordre de 1e-08,\n"
             << "  soit le niveau de l'epsilon machine du float (1,19e-07) : V2 est exacte\n"
             << "  a la precision du type. Contre V1, l'ecart est nul au bit pres, parce que\n"
             << "  les 31 termes supprimes de chaque somme etaient des zeros exacts.\n";
        cout << "\n  v2_validation.csv : ecrit\n";

        // -------------------------------------------------------------------
        if (doTiming) {
            cout << "\n[6] Chronometrage\n";

            const int PIPE_REPS = 1000;

            cout << "  Phase de chauffe globale (4000 chaines)...\n";
            stabilizeClocks(b, N);

            // Mesure 1 : chaine enchainee, c'est la mesure a publier.
            const double tV1  = timeChainPipelined(CHAIN_V1,  b, N, PIPE_REPS);
            const double tV2A = timeChainPipelined(CHAIN_V2A, b, N, PIPE_REPS);
            const double tV2B = timeChainPipelined(CHAIN_V2B, b, N, PIPE_REPS);

            // Mesure 2 : decomposition par etape, les trois chaines en alternance.
            ofstream tcsv("v2_timing.csv");
            if (!tcsv) throw runtime_error("Impossible de creer v2_timing.csv");
            tcsv << "chain,iteration,k1_us,k2_us,k3_us,k4_us,stage_sum_us\n";

            StageStats st[3];
            benchmarkStagesInterleaved(b, N, st, tcsv);
            tcsv.close();

            const Chain chains[3] = { CHAIN_V1, CHAIN_V2A, CHAIN_V2B };
            const double pipelined[3] = { tV1, tV2A, tV2B };

            ofstream scsv("v2_timing_summary.csv");
            if (!scsv) throw runtime_error("Impossible de creer v2_timing_summary.csv");
            scsv << "chain,chain_pipelined_us,speedup_vs_V1,"
                 << "k1_us,k2_us,k3_us,k4_us,stage_sum_us,warmups,repetitions,pipelined_reps\n";
            scsv << fixed << setprecision(4);

            cout << "\n  Mesure 1 : chaine enchainee, " << PIPE_REPS
                 << " executions consecutives (mesure publiee)\n";
            cout << "  " << left << setw(6) << "chaine"
                 << right << setw(14) << "us / chaine" << setw(10) << "gain" << "\n";
            for (int i = 0; i < 3; ++i)
                cout << "  " << left << setw(6) << chainName(chains[i]) << right << fixed
                     << setprecision(3) << setw(14) << pipelined[i]
                     << setw(10) << tV1 / pipelined[i] << "\n";

            cout << "\n  Mesure 2 : decomposition par etape, en alternance (diagnostic)\n";
            cout << "  " << left << setw(6) << "chaine"
                 << right << setw(10) << "k1" << setw(10) << "k2" << setw(10) << "k3"
                 << setw(10) << "k4" << setw(12) << "somme" << "  (us)\n";

            for (int i = 0; i < 3; ++i) {
                const double sum = mean(st[i].k1) + mean(st[i].k2)
                                 + mean(st[i].k3) + mean(st[i].k4);

                scsv << chainName(chains[i]) << "," << pipelined[i] << ","
                     << tV1 / pipelined[i] << ","
                     << mean(st[i].k1) << "," << mean(st[i].k2) << ","
                     << mean(st[i].k3) << "," << mean(st[i].k4) << "," << sum << ","
                     << WARMUP << "," << REPEAT << "," << PIPE_REPS << "\n";

                cout << "  " << left << setw(6) << chainName(chains[i]) << right << fixed
                     << setprecision(3)
                     << setw(10) << mean(st[i].k1) << setw(10) << mean(st[i].k2)
                     << setw(10) << mean(st[i].k3) << setw(10) << mean(st[i].k4)
                     << setw(12) << sum << "\n";
            }
            scsv.close();

            cout << "\n  Le meme noyau doit donner le meme temps dans V1 et V2A (k1).\n";
            cout << "  Un ecart notable signalerait un artefact de mesure, pas un gain.\n";
            cout << "\n  v2_timing.csv et v2_timing_summary.csv : ecrits\n";
        }
        else {
            cout << "\n[6] Chronometrage : ignore (mode validate)\n";
        }

        // -------------------------------------------------------------------
        cout << "\n[7] Export du resultat\n";

if (ok) {
    cout << "  Organisation exportee : V2B\n";
    exportMatrix("Ainv2_V2", Ainv2_V2B, N);
}

if (v3MatlabOk && v3V2Ok) {
    exportMatrix("Ainv2_V3", Ainv2_V3, N);
}

        // -------------------------------------------------------------------
        CUDA_CHECK(cudaFree(b.d_D));
        CUDA_CHECK(cudaFree(b.d_E));
        CUDA_CHECK(cudaFree(b.d_Dinv));
        CUDA_CHECK(cudaFree(b.d_dinv));
        CUDA_CHECK(cudaFree(b.d_T1));
        CUDA_CHECK(cudaFree(b.d_T2));
        CUDA_CHECK(cudaFree(b.d_Ainv2));

        cout << "\n============================================\n";
        cout << "VALIDATION V2 : " << (ok ? "PASS" : "FAIL") << "\n";
        cout << "============================================\n";
        return (ok && v3MatlabOk && v3V2Ok) ? 0 : 1;
    }
    catch (const exception& e) {
        cerr << "\nERREUR : " << e.what() << endl;
        return 1;
    }
}
