
#define NOMINMAX

#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <cmath>
#include <string>
#include <stdexcept>
#include <algorithm>
#include <chrono>
#include <numeric>
#include "cuda_helpers.h"
#include "NSE_V1.h"
#include "MP2_identity.h"

using namespace std;

// =====================================================
// Lecture des matrices MATLAB FP64 column-major
// Conversion vers row-major
// =====================================================

vector<double> readMatrix(
    const string& name,
    int rows,
    int cols)
{
    string path = "ref/" + name;

    // Verification du fichier HDR

    ifstream hdr(path + ".hdr");

    if (!hdr)
        throw runtime_error(
            "Impossible d'ouvrir " + path + ".hdr");

    string expected =
        "name=" + name +
        " rows=" + to_string(rows) +
        " cols=" + to_string(cols) +
        " type=double order=column-major";

    string metadata;
    getline(hdr, metadata);

    if (!metadata.empty() && metadata.back() == '\r')
        metadata.pop_back();

    if (metadata != expected)
        throw runtime_error(
            "Format HDR invalide : " + name);

    hdr.close();

    // Lecture du fichier binaire

    ifstream file(
        path + ".bin",
        ios::binary | ios::ate);

    if (!file)
        throw runtime_error(
            "Impossible d'ouvrir " + path + ".bin");

    size_t elements = rows * cols;
    size_t bytes = elements * sizeof(double);

    if (file.tellg() != static_cast<streamoff>(bytes))
        throw runtime_error(
            "Taille incorrecte : " + name);

    file.seekg(0, ios::beg);

    vector<double> columnMajor(elements);

    file.read(
        reinterpret_cast<char*>(columnMajor.data()),
        bytes);

    if (!file)
        throw runtime_error(
            "Erreur de lecture : " + name);

    file.close();

    // Conversion column-major vers row-major

    vector<double> rowMajor(elements);

    for (int i = 0; i < rows; i++)
    {
        for (int j = 0; j < cols; j++)
        {
            double value =
                columnMajor[j * rows + i];

            if (!std::isfinite(value))
                throw runtime_error(
                    "Valeur non finie : " + name);

            rowMajor[i * cols + j] = value;
        }
    }

    cout << name << ".bin : OK ("
        << rows << " x " << cols << ")" << endl;

    return rowMajor;
}

// =====================================================
// Verification de la sentinelle
// =====================================================

void checkSentinel()
{
    vector<double> S =
        readMatrix("sentinelle", 4, 3);

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 3; j++)
        {
            double expected =
                100 * (i + 1) + (j + 1);

            if (S[i * 3 + j] != expected)
                throw runtime_error(
                    "Erreur d'indexage MATLAB/CUDA");
        }
    }

    cout << "SENTINELLE : PASS" << endl;
}

// =====================================================
// Validation numerique
// =====================================================

bool validateMatrix(
    const string& name,
    const vector<float>& gpu,
    const vector<double>& ref,
    ofstream& csv)
{
    double maxError = 0.0;
    double sumSquared = 0.0;
    double sumRefSquared = 0.0;

    const double tolerance = 1e-6;

    for (size_t i = 0; i < gpu.size(); i++)
    {
        if (!std::isfinite(gpu[i]))
            throw runtime_error(
                "Resultat GPU non fini : " + name);

        double error =
            static_cast<double>(gpu[i]) - ref[i];

        maxError = max(maxError, abs(error));

        sumSquared += error * error;

        sumRefSquared += ref[i] * ref[i];
    }

    double rmse =
        sqrt(sumSquared / gpu.size());

    double relativeL2 =
        sumRefSquared > 0.0
        ? sqrt(sumSquared / sumRefSquared)
        : 0.0;

    bool passed = maxError <= tolerance;

    cout << "\nMatrice : " << name << endl;
    cout << "Erreur max : " << maxError << endl;
    cout << "RMSE       : " << rmse << endl;
    cout << "Erreur L2 relative : "
        << relativeL2 << endl;
    cout << "Statut : "
        << (passed ? "PASS" : "FAIL") << endl;

    csv << name << ","
        << maxError << ","
        << rmse << ","
        << relativeL2 << ","
        << tolerance << ","
        << (passed ? "PASS" : "FAIL")
        << "\n";

    return passed;
}

// =====================================================
// Exportation du resultat CUDA vers MATLAB
// FP64 column-major
// =====================================================

void exportMatrix(
    const string& name,
    const vector<float>& matrix,
    int N)
{
    ofstream file(
        name + ".bin",
        ios::binary);

    if (!file)
        throw runtime_error(
            "Erreur creation fichier BIN");

    for (int j = 0; j < N; j++)
    {
        for (int i = 0; i < N; i++)
        {
            double value =
                static_cast<double>(
                    matrix[i * N + j]);

            file.write(
                reinterpret_cast<const char*>(&value),
                sizeof(double));
        }
    }

    file.close();

    if (!file)
        throw runtime_error(
            "Erreur exportation BIN");

    ofstream hdr(name + ".hdr");

    if (!hdr)
        throw runtime_error(
            "Erreur creation fichier HDR");

    hdr << "name=" << name
        << " rows=" << N
        << " cols=" << N
        << " type=double"
        << " order=column-major\n";

    hdr.close();

    if (!hdr)
        throw runtime_error(
            "Erreur exportation HDR");

    cout << "\nExportation : "
        << name << ".bin : OK" << endl;
}

// =====================================================
// PROGRAMME PRINCIPAL
// =====================================================



void benchmarkV1(
    const vector<float>& D,
    const vector<float>& E,
    vector<float>& Ainv2,
    float* d_D,
    float* d_E,
    float* d_Dinv,
    float* d_T1,
    float* d_T2,
    float* d_Ainv2,
    int N)
{
    const int WARMUP = 5;
    const int REPEAT = 50;

    const size_t bytes =
        N * N * sizeof(float);

    // Creation des evenements CUDA
    cudaEvent_t ev[7];

    for (int i = 0; i < 7; i++)
    {
        CUDA_CHECK(cudaEventCreate(&ev[i]));
    }

    // Stockage des temps en microsecondes
    vector<double> h2dTimes;
    vector<double> inverseTimes;
    vector<double> gemm1Times;
    vector<double> gemm2Times;
    vector<double> subtractTimes;
    vector<double> d2hTimes;
    vector<double> gpuTimes;
    vector<double> totalTimes;
    vector<double> cpuTimes;

    // Creation du fichier CSV
    ofstream csv("v1_timing.csv");

    if (!csv)
        throw runtime_error(
            "Impossible de creer v1_timing.csv");

    csv << "Iteration,H2D_us,Inverse_us,"
        << "GEMM1_us,GEMM2_us,Subtract_us,"
        << "D2H_us,GPU_Total_us,"
        << "EndToEnd_us,CPU_Total_us\n";

    csv << fixed << setprecision(6);

    cout << "\n===== CUDA EVENTS V1 =====\n";

    cout << "Warmup = " << WARMUP << endl;
    cout << "Repetitions = " << REPEAT << endl;

    for (int r = 0; r < WARMUP + REPEAT; r++)
    {
        auto cpuStart =
            chrono::steady_clock::now();

        // -----------------------------------------
        // Transfert Host vers Device
        // -----------------------------------------

        CUDA_CHECK(cudaEventRecord(ev[0]));

        CUDA_CHECK(cudaMemcpy(
            d_D, D.data(), bytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_E, E.data(), bytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(ev[1]));

        // -----------------------------------------
        // Kernel 1 : inverse diagonale
        // -----------------------------------------

        launch_inverse_diagonal(
            d_D, d_Dinv, N);

        CUDA_CHECK(cudaEventRecord(ev[2]));

        // -----------------------------------------
        // Kernel 2 : premier GEMM
        // -----------------------------------------

        launch_k1_element(
            d_Dinv, d_E, d_T1, N);

        CUDA_CHECK(cudaEventRecord(ev[3]));

        // -----------------------------------------
        // Kernel 3 : deuxieme GEMM
        // -----------------------------------------

        launch_k1_element(
            d_T1, d_Dinv, d_T2, N);

        CUDA_CHECK(cudaEventRecord(ev[4]));

        // -----------------------------------------
        // Kernel 4 : soustraction
        // -----------------------------------------

        launch_subtract(
            d_Dinv, d_T2, d_Ainv2, N);

        CUDA_CHECK(cudaEventRecord(ev[5]));

        // -----------------------------------------
        // Transfert Device vers Host
        // Resultat final uniquement
        // -----------------------------------------

        CUDA_CHECK(cudaMemcpy(
            Ainv2.data(), d_Ainv2, bytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaEventRecord(ev[6]));

        CUDA_CHECK(cudaEventSynchronize(ev[6]));

        auto cpuEnd =
            chrono::steady_clock::now();

        // Ignorer les echauffements
        if (r < WARMUP)
            continue;

        float h2d = 0.0f;
        float inverse = 0.0f;
        float gemm1 = 0.0f;
        float gemm2 = 0.0f;
        float subtract = 0.0f;
        float d2h = 0.0f;
        float gpuTotal = 0.0f;
        float total = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &h2d, ev[0], ev[1]));

        CUDA_CHECK(cudaEventElapsedTime(
            &inverse, ev[1], ev[2]));

        CUDA_CHECK(cudaEventElapsedTime(
            &gemm1, ev[2], ev[3]));

        CUDA_CHECK(cudaEventElapsedTime(
            &gemm2, ev[3], ev[4]));

        CUDA_CHECK(cudaEventElapsedTime(
            &subtract, ev[4], ev[5]));

        CUDA_CHECK(cudaEventElapsedTime(
            &d2h, ev[5], ev[6]));

        CUDA_CHECK(cudaEventElapsedTime(
            &gpuTotal, ev[1], ev[5]));

        CUDA_CHECK(cudaEventElapsedTime(
            &total, ev[0], ev[6]));

        // Conversion millisecondes -> microsecondes
        h2d *= 1000.0f;
        inverse *= 1000.0f;
        gemm1 *= 1000.0f;
        gemm2 *= 1000.0f;
        subtract *= 1000.0f;
        d2h *= 1000.0f;
        gpuTotal *= 1000.0f;
        total *= 1000.0f;

        double cpuTotal =
            chrono::duration<double, micro>(
                cpuEnd - cpuStart).count();

        // Sauvegarde des mesures
        h2dTimes.push_back(h2d);
        inverseTimes.push_back(inverse);
        gemm1Times.push_back(gemm1);
        gemm2Times.push_back(gemm2);
        subtractTimes.push_back(subtract);
        d2hTimes.push_back(d2h);
        gpuTimes.push_back(gpuTotal);
        totalTimes.push_back(total);
        cpuTimes.push_back(cpuTotal);

        // Ecriture dans le CSV
        csv << r - WARMUP + 1 << ","
            << h2d << ","
            << inverse << ","
            << gemm1 << ","
            << gemm2 << ","
            << subtract << ","
            << d2h << ","
            << gpuTotal << ","
            << total << ","
            << cpuTotal << "\n";
    }

    csv.close();

    if (!csv)
        throw runtime_error(
            "Erreur ecriture v1_timing.csv");

    // Calcul des moyennes
    auto average = [](const vector<double>& v)
    {
        return accumulate(
            v.begin(), v.end(), 0.0) / v.size();
    };

    cout << fixed << setprecision(6);

    cout << "\n===== TEMPS MOYENS (us) =====\n";

    cout << "H2D         : "
        << average(h2dTimes) << endl;

    cout << "Inverse     : "
        << average(inverseTimes) << endl;

    cout << "GEMM 1      : "
        << average(gemm1Times) << endl;

    cout << "GEMM 2      : "
        << average(gemm2Times) << endl;

    cout << "Soustraction: "
        << average(subtractTimes) << endl;

    cout << "D2H         : "
        << average(d2hTimes) << endl;

    cout << "GPU Total   : "
        << average(gpuTimes) << endl;

    cout << "End-to-End  : "
        << average(totalTimes) << endl;

    cout << "CPU Total   : "
        << average(cpuTimes) << endl;

    // Destruction des evenements
    for (int i = 0; i < 7; i++)
    {
        CUDA_CHECK(cudaEventDestroy(ev[i]));
    }

    cout << "\nv1_timing.csv : OK\n";
}




int main()
{
    try
    {
        const int N = 32;
        const int elements = N * N;

        const size_t bytes =
            elements * sizeof(float);

        cout << "====================================\n";
        cout << "GEI1084 - MINI PROJET II\n";
        cout << "CUDA V1 - NSE2 GENERIQUE\n";
        cout << "TEAM = 05\n";
        cout << "MP2_TOKEN = MP2-CAC3D96B\n";
        cout << "SEED = 1906604014\n";
        cout << "MODE = VALIDATION MATLAB\n";
        cout << "====================================\n";

        cout << scientific << setprecision(10);

        // =============================================
        // 1. Verification de la sentinelle
        // =============================================

        checkSentinel();

        // =============================================
        // 2. Lecture des references MATLAB
        // =============================================

        vector<double> A =
            readMatrix("A", N, N);

        vector<double> ref_Dinv =
            readMatrix("Dinv", N, N);

        vector<double> ref_T1 =
            readMatrix("T1", N, N);

        vector<double> ref_T2 =
            readMatrix("T2", N, N);

        vector<double> ref_Ainv2 =
            readMatrix("Ainv2", N, N);

        // =============================================
        // 3. Allocation des matrices CPU
        // =============================================

        vector<float> D(elements, 0.0f);
        vector<float> E(elements, 0.0f);

        vector<float> Dinv(elements);
        vector<float> T1(elements);
        vector<float> T2(elements);
        vector<float> Ainv2(elements);

        // =============================================
        // 4. Decomposition A = D + E
        // =============================================

        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                int idx = i * N + j;

                if (i == j)
                    D[idx] = static_cast<float>(A[idx]);
                else
                    E[idx] = static_cast<float>(A[idx]);
            }
        }

        for (int i = 0; i < N; i++)
        {
            float value = D[i * N + i];

            if (!std::isfinite(value) || value <= 0.0f)
                throw runtime_error(
                    "Diagonale de D invalide");
        }

        cout << "\nDecomposition A = D + E : OK\n";

        // =============================================
        // 5. Allocation GPU
        // =============================================

        float* d_D = nullptr;
        float* d_E = nullptr;
        float* d_Dinv = nullptr;
        float* d_T1 = nullptr;
        float* d_T2 = nullptr;
        float* d_Ainv2 = nullptr;

        CUDA_CHECK(cudaMalloc(
            (void**)&d_D, bytes));

        CUDA_CHECK(cudaMalloc(
            (void**)&d_E, bytes));

        CUDA_CHECK(cudaMalloc(
            (void**)&d_Dinv, bytes));

        CUDA_CHECK(cudaMalloc(
            (void**)&d_T1, bytes));

        CUDA_CHECK(cudaMalloc(
            (void**)&d_T2, bytes));

        CUDA_CHECK(cudaMalloc(
            (void**)&d_Ainv2, bytes));

        cout << "Allocation GPU : OK\n";

        // =============================================
        // 6. Transfert H2D
        // =============================================

        CUDA_CHECK(cudaMemcpy(
            d_D, D.data(), bytes,
            cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemcpy(
            d_E, E.data(), bytes,
            cudaMemcpyHostToDevice));

        cout << "Transfert H2D : OK\n";

        // =============================================
        // 7. Execution de la chaine CUDA V1
        // =============================================

        launch_inverse_diagonal(
            d_D, d_Dinv, N);

        launch_k1_element(
            d_Dinv, d_E, d_T1, N);

        launch_k1_element(
            d_T1, d_Dinv, d_T2, N);

        launch_subtract(
            d_Dinv, d_T2, d_Ainv2, N);

        CUDA_CHECK(cudaDeviceSynchronize());

        cout << "Execution CUDA : OK\n";

        // =============================================
        // 8. Recuperation des matrices pour validation
        // =============================================

        CUDA_CHECK(cudaMemcpy(
            Dinv.data(), d_Dinv, bytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            T1.data(), d_T1, bytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            T2.data(), d_T2, bytes,
            cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaMemcpy(
            Ainv2.data(), d_Ainv2, bytes,
            cudaMemcpyDeviceToHost));

        cout << "Transfert D2H : OK\n";
        // =============================================
       //- Chronometrage CUDA Events
      // =============================================

        benchmarkV1(
            D,E, Ainv2,
            d_D, d_E, d_Dinv,
            d_T1, d_T2, d_Ainv2, N
        );
        // =============================================
        // 9. Liberation GPU
        // =============================================

        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_E));
        CUDA_CHECK(cudaFree(d_Dinv));
        CUDA_CHECK(cudaFree(d_T1));
        CUDA_CHECK(cudaFree(d_T2));
        CUDA_CHECK(cudaFree(d_Ainv2));

        cout << "Liberation GPU : OK\n";
        cout << scientific << setprecision(10);
        // =============================================
        // 10. Validation avec MATLAB
        // =============================================

        ofstream csv("v1_validation.csv");

        if (!csv)
            throw runtime_error(
                "Impossible de creer v1_validation.csv");

        csv << scientific << setprecision(12);

        csv << "Matrix,MaxAbsError,RMSE,"
            << "RelativeL2,Tolerance,Status\n";

        bool ok1 = validateMatrix(
            "Dinv", Dinv, ref_Dinv, csv);

        bool ok2 = validateMatrix(
            "T1", T1, ref_T1, csv);

        bool ok3 = validateMatrix(
            "T2", T2, ref_T2, csv);

        bool ok4 = validateMatrix(
            "Ainv2", Ainv2, ref_Ainv2, csv);

        csv.close();

        if (!csv)
            throw runtime_error(
                "Erreur ecriture CSV");

        bool passed = ok1 && ok2 && ok3 && ok4;

        // =============================================
        // 11. Exportation du resultat valide
        // =============================================

        if (passed)
            exportMatrix("Ainv2_V1", Ainv2, N);

        cout << "\n====================================\n";

        cout << "VALIDATION MATLAB/CUDA : "
            << (passed ? "PASS" : "FAIL")
            << endl;

        cout << "v1_validation.csv : OK\n";

        cout << "====================================\n";

        return passed ? 0 : 1;
    }

    catch (const exception& e)
    {
        cerr << "\nERREUR : " << e.what() << endl;

        return 1;
    }
}
