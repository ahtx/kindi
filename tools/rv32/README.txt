RV32 exact-integer oracle, vendored from Kraken-x (riteshnair/Kraken-x).
Kraken-x is the author's own work, so it is used here with permission.

Files: include/krk/{common,rv32,rv32_calc}.hpp, src/{rv32,rv32_calc}.cpp
Built by tools/rv32_check.py; used only in tests, never in the inference path.
Purpose: an independent, overflow-checked integer implementation of the packing
and dot arithmetic that the HIP kernels execute (5-trit base-3 packing, ternary
dots, the dp4a bias identity), so a silent integer bug cannot pass both a C
reference and an emulated RISC-V core.
