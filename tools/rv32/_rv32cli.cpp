#include "krk/rv32_calc.hpp"
#include <cstdio>
#include <string>
int main(int argc, char** argv){ if(argc<2) return 2; krk::Rv32CalcResult r; std::string e; if(!krk::rv32_calculate(argv[1], &r, &e)){ printf("ERR %s\n", e.c_str()); return 1; } printf("%d %llu %llu\n", r.value, (unsigned long long)r.instructions, (unsigned long long)r.state_hash); return 0; }
