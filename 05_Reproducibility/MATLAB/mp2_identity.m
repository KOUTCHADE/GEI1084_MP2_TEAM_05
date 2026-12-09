function [token, seed, h] = mp2_identity(pc)
%MP2_IDENTITY  Derive MP2_TOKEN et SEED a partir du code permanent (8 chiffres).
%   [token, seed] = mp2_identity()     lit getenv('GEI1084_PC8')
%   [token, seed] = mp2_identity(pc)   utilise la chaine pc (vecteur de test)
%
%   Meme regle que mp2_identity.h (C++/CUDA) :
%     h = FNV-1a 32 bits sur les 8 caracteres ASCII
%     SEED      = bitand(bitxor(h, 0xBB67AE85), 0x7FFFFFFF)
%     MP2_TOKEN = 'MP2-' + h en hexadecimal majuscule sur 8 caracteres
%
%   Usage dans le script de reference, avant tout tirage aleatoire :
%     [token, seed] = mp2_identity();
%     rng(seed, 'twister');
%
%   Vecteur de test (code fictif) :
%     mp2_identity('12345678') -> MP2-0AA8ABCD, SEED = 835650888
%
%   La multiplication modulo 2^32 est faite en double, en decoupant le
%   nombre premier FNV (16777619 = 2^24 + 403) : MATLAB sature en uint32,
%   et chaque produit intermediaire reste < 2^53, donc exact.

if nargin < 1
    pc = getenv('GEI1084_PC8');
    if isempty(pc)
        error('mp2_identity:env', 'Definir GEI1084_PC8 (8 chiffres du code permanent).');
    end
end
pc = char(pc);
if numel(pc) ~= 8 || any(pc < '0' | pc > '9')
    error('mp2_identity:format', 'GEI1084_PC8 doit contenir exactement huit chiffres.');
end

TWO32 = 4294967296;
h = 2166136261;                                  % FNV offset basis
for i = 1:8
    h = double(bitxor(uint32(h), uint32(pc(i))));
    % h * 16777619 mod 2^32 = (h*403 + mod(h,256)*2^24) mod 2^32
    h = mod(h * 403 + mod(h, 256) * 16777216, TWO32);
end
h = uint32(h);

seed  = double(bitand(bitxor(h, uint32(hex2dec('BB67AE85'))), uint32(hex2dec('7FFFFFFF'))));
token = sprintf('MP2-%08X', h);
end
