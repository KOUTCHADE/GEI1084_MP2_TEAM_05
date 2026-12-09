# Compiler V4

Depuis une invite x64 Native Tools pour Visual Studio avec le CUDA Toolkit accessible via le PATH, exécuter compile_v4.bat depuis ce dossier. Le script produit mp2.exe. L’architecture par défaut est sm_89 (RTX 4060 Laptop). Pour une RTX 2080 Ti, exécuter compile_v4.bat sm_75.

Le programme hôte mp2_main.cu provient du projet d’équipe. Le chemin de son inclusion v4_batch.h a été adapté à son nouvel emplacement. Les sources communes et celles de V1 à V3 sont des dépendances de compilation du main partagé. Pour exécuter le mode V4, utiliser les données MATLAB et l’identité du projet d’équipe selon ses instructions d’exécution.


Organisation dans le depot : toutes les sources du programme commun mp2.exe (V1 a V3 de reference + V4) sont dans 02_CUDA/V4/src, les en-tetes dans 02_CUDA/V4/common. Les en-tetes STL sont confines a mp2_common.h, inclus seulement par les fichiers .cpp (mp2_main.cpp, v4_batch.cpp) ; les .cu n'incluent que mp2_cuda.h (contrainte nvcc 11.2 + MSVC 14.29 du labo). Campagne complete au labo : run_v4_labo.bat.
