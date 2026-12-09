// GEI1084 MP2 - Outils hote communs : verification CUDA, E/S des fichiers d'echange MATLAB,
// metriques d'erreur, statistiques de temps. Convention : matrices en ordre LIGNE-MAJEUR.
#pragma once
#include "mp2_cuda.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <map>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

template <typename T>
inline std::vector<T> read_bin(const std::string& path, size_t count) {
    std::vector<T> v(count);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("Fichier introuvable : " + path);
    size_t n = std::fread(v.data(), sizeof(T), count, f);
    std::fclose(f);
    if (n != count) throw std::runtime_error("Taille inattendue : " + path);
    return v;
}
template <typename T>
inline void write_bin(const std::string& path, const T* p, size_t count) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("Ecriture impossible : " + path);
    std::fwrite(p, sizeof(T), count, f); std::fclose(f);
}
inline std::map<std::string, std::string> read_kv(const std::string& path) {
    std::map<std::string, std::string> kv; std::ifstream in(path); std::string line;
    if (!in) throw std::runtime_error("Fichier introuvable : " + path);
    while (std::getline(in, line)) {
        size_t p = line.find('='); if (p == std::string::npos) continue;
        auto trim = [](std::string s) { s.erase(0, s.find_first_not_of(" \t\r")); s.erase(s.find_last_not_of(" \t\r") + 1); return s; };
        kv[trim(line.substr(0, p))] = trim(line.substr(p + 1));
    }
    return kv;
}
struct ErrStat { double max_abs = 0, rel_f = 0; bool pass = false; };
template <typename TG, typename TR>
inline ErrStat compare(const TG* g, const TR* r, size_t n, double tol = TOL_REL_F) {
    double num = 0, den = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) { double d = (double)g[i] - (double)r[i]; num += d * d; den += (double)r[i] * (double)r[i]; mx = std::max(mx, std::fabs(d)); }
    ErrStat s; s.max_abs = mx; s.rel_f = std::sqrt(num) / (std::sqrt(den) + 1e-300); s.pass = std::isfinite(s.rel_f) && s.rel_f <= tol; return s;
}
struct Stat { double mean = 0, sd = 0, mn = 0, mx = 0, med = 0; int n = 0; };
inline Stat stats(std::vector<double> v) {
    Stat s; s.n = (int)v.size(); if (v.empty()) return s;
    double sum = 0; for (double x : v) sum += x; s.mean = sum / v.size();
    double q = 0; for (double x : v) q += (x - s.mean) * (x - s.mean); s.sd = v.size() > 1 ? std::sqrt(q / (v.size() - 1)) : 0;
    std::sort(v.begin(), v.end()); s.mn = v.front(); s.mx = v.back(); s.med = v[v.size() / 2]; return s;
}
inline const char* ps(bool b) { return b ? "PASS" : "FAIL"; }
