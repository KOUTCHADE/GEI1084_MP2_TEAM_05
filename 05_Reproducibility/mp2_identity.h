#pragma once
// Identite MP2 (MP2_TOKEN / SEED) derivee localement du code permanent.
// Meme schema que lab6_identity.h (FNV-1a 32 bits sur GEI1084_PC8),
// avec le prefixe "MP2-" et la constante 0xBB67AE85.
// Le code permanent est lu dans la variable d'environnement GEI1084_PC8
// et n'est jamais ecrit dans un fichier remis.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

struct MP2Identity { uint32_t hash, seed; std::string token; };

static const uint32_t MP2_FNV_OFFSET = 2166136261u;
static const uint32_t MP2_FNV_PRIME  = 16777619u;
static const uint32_t MP2_SEED_SALT  = 0xBB67AE85u;  // 2e mot des valeurs initiales SHA-256

// Calcul pur, utilisable pour un vecteur de test (code fictif).
inline MP2Identity mp2_identity_from_digits(const char* pc){
 if(!pc || std::strlen(pc)!=8) throw std::runtime_error("GEI1084_PC8 must contain exactly eight digits.");
 for(int i=0;i<8;++i) if(pc[i]<'0'||pc[i]>'9') throw std::runtime_error("GEI1084_PC8 must contain exactly eight digits.");
 uint32_t h=MP2_FNV_OFFSET;
 for(int i=0;i<8;++i){ h^=static_cast<uint8_t>(pc[i]); h*=MP2_FNV_PRIME; }
 MP2Identity id{}; id.hash=h; id.seed=(h^MP2_SEED_SALT)&0x7fffffffu;
 std::ostringstream oss; oss<<"MP2-"<<std::uppercase<<std::hex<<std::setw(8)<<std::setfill('0')<<h;
 id.token=oss.str(); return id;
}

inline MP2Identity mp2_identity_from_env(){
 const char* pc=std::getenv("GEI1084_PC8");
 if(!pc) throw std::runtime_error("Set GEI1084_PC8 to the 8-digit part of your permanent code.");
 return mp2_identity_from_digits(pc);
}

inline void mp2_print_identity(const MP2Identity& id){
 std::cout<<"MP2_TOKEN="<<id.token<<",SEED="<<id.seed<<"\n";
}
