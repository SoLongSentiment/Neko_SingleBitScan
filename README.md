# Neko_SingleBitScan

Watched https://www.youtube.com/shorts/1DPJTIJrf3E?feature=share and decided it would be fun.

Utility for counting "isolated 1s" (islands) in a 2D bit-grid. Optimized for **AVX-512**, and **SWAR**.

The core logic uses branchless bit-parallel operations to process rows as streams of 64-bit words, identifying bits that have no neighbors in a 3x3 Moore neighborhood.


## Performance
*Tested on **Intel Core i5-11400H** .*


| Mode | Block Size | Found Islands | Throughput (GBp/s) |
| :--- | :--- | :--- | :--- |
| **Small** | 1 Block | 160.0 Million | 41.4 |
| **Standard** | 4 Blocks | 640.0 Million | 154.0 |
| **Large** | 16 Blocks | 2.56 Billion | 248.3 |
| **32** | 32 Blocks | 5.12 Billion | 212.3 |
| **64** | 64 Blocks | 10.24 Billion | 117.9 |
| **128** | 128 Blocks | 20.48 Billion | 16.2 |
