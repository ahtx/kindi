"""Intel Arc A770 (Alchemist) OpenCL engine for `kindi/arc`.

The Xe2 kernels in `kindi/arc` use 2-D block reads and DPAS, which the Alchemist
compiler does not support.  The A770 path keeps the same `kindi arc pack` /
`kindi serve` / `kindi verify` commands but runs a separate OpenCL kernel set
compiled at load time by the installed Intel OpenCL driver.
"""
