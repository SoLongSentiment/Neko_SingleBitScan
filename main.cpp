#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <cstring>
#include <immintrin.h> 
#include <cstdint>
#include <string>
#include <atomic>
#include <iomanip> 
#include <windows.h>

#if defined(__clang__) || defined(__GNUC__)
// batch p
#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#define VECTORIZE _Pragma("clang loop vectorize(enable) interleave(enable)")
#define ALWAYS_INLINE __attribute__((always_inline))
#else
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
#define VECTORIZE
#define ALWAYS_INLINE
#endif

template <size_t Align>
class UniversalArena {
    static_assert((Align & (Align - 1)) == 0, "Align must be power of 2");
private:
    uint8_t *buffer;
    size_t capacity;
    size_t offset;
public:
UniversalArena(const UniversalArena&) = delete;
    explicit UniversalArena(size_t size) : capacity(size), offset(0) {
        size = (size + Align - 1) & ~(Align - 1);
#if defined(_WIN32)
        buffer = static_cast<uint8_t *>(_aligned_malloc(size, Align));
#else
        buffer = static_cast<uint8_t *>(std::aligned_alloc(Align, size));
#endif
    }
    ~UniversalArena() {
#if defined(_WIN32) 
        _aligned_free(buffer); 
#else 
        free(buffer); 
#endif
    }

    [[nodiscard]] ALWAYS_INLINE void *alloc(size_t n) {
        
        constexpr size_t mask = Align - 1;
        size_t aligned_n = (n + mask) & ~mask;

        if (UNLIKELY(offset + aligned_n > capacity)) 
        {
            printf("FATAL: Arena Out of M! Requested: %zu, Left: %zu", aligned_n, capacity - offset);
            return nullptr;
            }

        void *ptr = buffer + offset;
        offset += aligned_n;
        return ptr;
    }

    void reset() { offset = 0; }
    size_t get_used() const { return offset; }
    void* get_current_ptr() { return buffer + offset; }
    void set_offset(size_t new_offset) { offset = new_offset; }
    size_t current_offset() const { return offset; }
};

void optimize_system_for_bench()
{

    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);

    // SetProcessAffinityMask(GetCurrentProcess(), 0xFFF);
}

void shiftLeft(const std::vector<uint64_t> &src, std::vector<uint64_t> &dest)
{
    uint64_t carry = 0;
    for (int i = 0; i < src.size(); ++i)
    {
        dest[i] = (src[i] << 1) | carry;
        carry = src[i] >> 63;
    }
}

void shiftRight(const std::vector<uint64_t> &src, std::vector<uint64_t> &dest)
{
    uint64_t carry = 0;
    for (int i = (int)src.size() - 1; i >= 0; --i)
    {
        dest[i] = (src[i] >> 1) | (carry << 63);
        carry = src[i] & 1;
    }
}

using Row = std::vector<uint64_t>;

ALWAYS_INLINE void computeCloud(const uint64_t *src, uint64_t *dst,
                                size_t blocks)
{
    uint64_t cl = 0;
    for (size_t b = 0; b < blocks; ++b)
    {
        dst[b] = src[b] | (src[b] << 1) | cl;
        cl = src[b] >> 63;
    }
    uint64_t cr = 0;
    for (int b = (int)blocks - 1; b >= 0; --b)
    {
        dst[b] |= (src[b] >> 1) | (cr << 63);
        cr = src[b] & 1;
    }
}

template <size_t B>
ALWAYS_INLINE void computeCloudTemplated(const uint64_t *src, uint64_t *dst)
{
    uint64_t cl = 0;
    for (size_t b = 0; b < B; ++b)
    {
        dst[b] = src[b] | (src[b] << 1) | cl;
        cl = src[b] >> 63;
    }
    uint64_t cr = 0;
    for (int b = (int)B - 1; b >= 0; --b)
    {
        dst[b] |= (src[b] >> 1) | (cr << 63);
        cr = src[b] & 1;
    }
}

template <size_t B>
size_t solveUniversalWorker(const uint64_t *grid, size_t rows,
                            size_t effective_width, size_t pitch,
                            const uint64_t *left_ptr = nullptr,
                            const uint64_t *right_ptr = nullptr)
{

    const size_t bits_in_last = effective_width % 64;
    const uint64_t last_mask =
        (bits_in_last == 0) ? ~0ULL : (1ULL << bits_in_last) - 1;

    SYSTEM_INFO sysInfo;
    GetSystemInfo(&sysInfo);
    int num_workers =
        sysInfo.dwNumberOfProcessors > 1 ? sysInfo.dwNumberOfProcessors - 1 : 1;

    std::vector<std::thread> workers;
    std::vector<size_t> results(num_workers, 0);
    size_t rows_per_worker = rows / num_workers;

    for (int t = 0; t < num_workers; ++t)
    {
        workers.emplace_back(
            [&, t, last_mask, pitch]()
            {
                size_t start = t * rows_per_worker;
                size_t end =
                    (t == num_workers - 1) ? rows : (t + 1) * rows_per_worker;
                size_t local_total = 0;

                uint64_t r_curr[B], r_next[B];
                uint64_t p_c[B], c_c[B], n_c[B];
                uint64_t L[B], R[B];

                auto load_and_mask = [&](const uint64_t *src, uint64_t *dst)
                {
                    for (size_t b = 0; b < B; ++b)
                        dst[b] = src[b];
                    dst[B - 1] &= last_mask;
                };

                if (start > 0)
                {
                    uint64_t tmp[B];
                    load_and_mask(&grid[(start - 1) * pitch], tmp);
                    computeCloudTemplated<B>(tmp, p_c);
                }
                else
                    std::memset(p_c, 0, B * 8);

                load_and_mask(&grid[start * pitch], r_curr);
                computeCloudTemplated<B>(r_curr, c_c);

                for (size_t i = start; i < end - 1; ++i)
                {
                    load_and_mask(&grid[(i + 1) * pitch], r_next);
                    computeCloudTemplated<B>(r_next, n_c);

                    uint64_t cl = left_ptr ? (left_ptr[i * pitch] >> 63) : 0;
                    for (size_t b = 0; b < B; ++b)
                    {
                        L[b] = (r_curr[b] << 1) | cl;
                        cl = r_curr[b] >> 63;
                    }

                    uint64_t cr = right_ptr ? (right_ptr[i * pitch] & 1) : 0;
                    for (int b = (int)B - 1; b >= 0; --b)
                    {
                        R[b] = (r_curr[b] >> 1) | (cr << 63);
                        cr = r_curr[b] & 1;
                    }

                    for (size_t b = 0; b < B; ++b)
                    {
                        uint64_t lonely = r_curr[b] & ~L[b] & ~R[b];
                        local_total +=
                            __builtin_popcountll(lonely & ~(p_c[b] | n_c[b]));
                    }

                    for (size_t b = 0; b < B; ++b)
                    {
                        p_c[b] = c_c[b];
                        c_c[b] = n_c[b];
                        r_curr[b] = r_next[b];
                    }
                }

                results[t] = local_total;
            });
    }

    size_t total = 0;
    for (auto &w : workers)
        w.join();
    for (auto r : results)
        total += r;
    return total;
}

constexpr size_t STRIDE = 32;

template <size_t B, size_t offset = 0>
size_t solveStriped(const uint64_t *grid, size_t rows, size_t effective_width,
                    size_t total_blocks)
{
    if constexpr (B <= STRIDE)
    {

        const uint64_t *left = (offset > 0) ? (grid - 1) : nullptr;
        return solveUniversalWorker<B>(grid, rows, effective_width,
                                       total_blocks, left, nullptr);
    }
    else
    {
        const uint64_t *left = (offset > 0) ? (grid - 1) : nullptr;
        const uint64_t *right = grid + STRIDE;

        size_t total = solveUniversalWorker<STRIDE>(grid, rows, STRIDE * 64,
                                                    total_blocks, left, right);

        total += solveStriped<B - STRIDE, offset + STRIDE>(
            grid + STRIDE, rows, effective_width - STRIDE * 64, total_blocks);

        return total;
    }
}

ALWAYS_INLINE __m512i shiftLeft512(__m512i v, uint64_t L_carry)
{
    __m512i sll = _mm512_slli_epi64(v, 1);
    __m512i carry = _mm512_srli_epi64(v, 63);

    __m512i rotated = _mm512_permutexvar_epi64(
        _mm512_set_epi64(6, 5, 4, 3, 2, 1, 0, 7), carry);

    __m512i mask = _mm512_set_epi64(-1, -1, -1, -1, -1, -1, -1, 0);
    __m512i external_carry = _mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, L_carry);

    return _mm512_or_si512(
        sll, _mm512_or_si512(_mm512_and_si512(rotated, mask), external_carry));
}

ALWAYS_INLINE __m512i shiftRight512(__m512i v, uint64_t R_carry)
{
    __m512i srl = _mm512_srli_epi64(v, 1);
    __m512i carry = _mm512_slli_epi64(v, 63);

    __m512i rotated = _mm512_permutexvar_epi64(
        _mm512_set_epi64(0, 7, 6, 5, 4, 3, 2, 1), carry);

    __m512i mask = _mm512_set_epi64(0, -1, -1, -1, -1, -1, -1, -1);
    __m512i external_carry = _mm512_set_epi64(R_carry, 0, 0, 0, 0, 0, 0, 0);

    return _mm512_or_si512(
        srl, _mm512_or_si512(_mm512_and_si512(rotated, mask), external_carry));
}

ALWAYS_INLINE __m512i getCloud512(__m512i v, const uint64_t *left_ptr,
                                  const uint64_t *right_ptr, size_t row_idx,
                                  size_t pitch)
{

    uint64_t L = (left_ptr) ? (left_ptr[row_idx * pitch] >> 63) : 0;
    uint64_t R = (right_ptr) ? (right_ptr[row_idx * pitch] & 1) : 0;

    __m512i sl = shiftLeft512(v, L);
    __m512i sr = shiftRight512(v, R);

    return _mm512_or_si512(v, _mm512_or_si512(sl, sr));
}

template <size_t B>
size_t solveAVX512_Internal(const uint64_t *grid, size_t rows,
                            size_t effective_width, size_t pitch,
                            const uint64_t *left_ptr, const uint64_t *right_ptr)
{
    const uint64_t last_mask_val = (effective_width % 64 == 0)
                                       ? ~0ULL
                                       : (1ULL << (effective_width % 64)) - 1;
    uint64_t masks_arr[8] = {~0ULL, ~0ULL, ~0ULL, ~0ULL,
                             ~0ULL, ~0ULL, ~0ULL, last_mask_val};
    __m512i last_block_mask = _mm512_loadu_si512((__m512i *)masks_arr);

    SYSTEM_INFO sysInfo;
    GetSystemInfo(&sysInfo);
    int num_workers =
        sysInfo.dwNumberOfProcessors > 1 ? sysInfo.dwNumberOfProcessors - 1 : 1;
    std::vector<std::thread> workers;
    std::vector<size_t> results(num_workers, 0);
    size_t rpw = rows / num_workers;

    for (int t = 0; t < num_workers; ++t)
    {
        workers.emplace_back(
            [&, t, pitch, left_ptr, right_ptr, last_block_mask]()
            {
                size_t start = t * rpw;
                size_t end = (t == num_workers - 1) ? rows : (t + 1) * rpw;
                size_t local_total = 0;

                __m512i r_curr, r_next, p_c, c_c, n_c;

                auto load = [&](size_t idx)
                {
                    __m512i r =
                        _mm512_loadu_si512((__m512i *)&grid[idx * pitch]);
                    return (effective_width < 512)
                               ? _mm512_and_si512(r, last_block_mask)
                               : r;
                };

                __m512i r_prev =
                    (start > 0) ? load(start - 1) : _mm512_setzero_si512();
                p_c = (start > 0) ? getCloud512(r_prev, left_ptr, right_ptr,
                                                start - 1, pitch)
                                  : _mm512_setzero_si512();

                r_curr = load(start);
                c_c = getCloud512(r_curr, left_ptr, right_ptr, start, pitch);

                for (size_t i = start; i < end; ++i)
                {

                    if (i < rows - 1)
                    {
                        r_next = load(i + 1);
                        n_c = getCloud512(r_next, left_ptr, right_ptr, i + 1,
                                          pitch);
                    }
                    else
                    {
                        r_next = _mm512_setzero_si512();
                        n_c = _mm512_setzero_si512();
                    }

                    uint64_t lc = left_ptr ? (left_ptr[i * pitch] >> 63) : 0;
                    uint64_t rc = right_ptr ? (right_ptr[i * pitch] & 1) : 0;

                    __m512i L = shiftLeft512(r_curr, lc);
                    __m512i R = shiftRight512(r_curr, rc);

                    __m512i lonely =
                        _mm512_andnot_si512(_mm512_or_si512(L, R), r_curr);
                    __m512i isolated =
                        _mm512_andnot_si512(_mm512_or_si512(p_c, n_c), lonely);

                    local_total +=
                        _mm512_reduce_add_epi64(_mm512_popcnt_epi64(isolated));

                    p_c = c_c;
                    c_c = n_c;
                    r_curr = r_next;
                }
                results[t] = local_total;
            });
    }
    for (auto &w : workers)
        w.join();
    size_t total = 0;
    for (auto r : results)
        total += r;
    return total;
}

ALWAYS_INLINE __m512i getCloud512(__m512i v, uint64_t L, uint64_t R)
{
    return _mm512_or_si512(
        v, _mm512_or_si512(shiftLeft512(v, L), shiftRight512(v, R)));
}

template <size_t Z, size_t ZMM_COUNT, size_t B>
ALWAYS_INLINE void process_row_blocks(const uint64_t *row_ptr, __m512i *r_c,
                                      __m512i *p_c, __m512i *n_c,
                                      __m512i last_mask, size_t &local_total)
{
    if constexpr (Z < ZMM_COUNT)
    {

        uint64_t lc = (Z > 0) ? (row_ptr[Z * 8 - 1] >> 63) : 0;
        uint64_t rc = (Z < ZMM_COUNT - 1) ? (row_ptr[(Z + 1) * 8] & 1) : 0;

        __m512i curr = r_c[Z];
        __m512i L = shiftLeft512(curr, lc);
        __m512i R = shiftRight512(curr, rc);

        __m512i lonely = _mm512_andnot_si512(_mm512_or_si512(L, R), curr);
        __m512i isolated =
            _mm512_andnot_si512(_mm512_or_si512(p_c[Z], n_c[Z]), lonely);

        local_total += _mm512_reduce_add_epi64(_mm512_popcnt_epi64(isolated));

        process_row_blocks<Z + 1, ZMM_COUNT, B>(row_ptr, r_c, p_c, n_c,
                                                last_mask, local_total);
    }
}

template <size_t B>
size_t solveAVX512_Hyper(const uint64_t *grid, size_t rows, size_t bit_width)
{
    static_assert(B % 8 == 0, "B must be multiple of 8");
    constexpr size_t ZMM_COUNT = B / 8;

    const uint64_t last_mask_val =
        (bit_width % 64 == 0) ? ~0ULL : (1ULL << (bit_width % 64)) - 1;
    alignas(64) uint64_t m[8] = {~0ULL, ~0ULL, ~0ULL, ~0ULL,
                                 ~0ULL, ~0ULL, ~0ULL, last_mask_val};
    __m512i last_zmm_mask = _mm512_load_si512((__m512i *)m);

    SYSTEM_INFO sysInfo;
    GetSystemInfo(&sysInfo);
    int num_workers =
        sysInfo.dwNumberOfProcessors > 1 ? sysInfo.dwNumberOfProcessors - 1 : 1;
    std::vector<std::thread> workers;
    std::vector<size_t> results(num_workers, 0);
    size_t rpw = rows / num_workers;

    for (int t = 0; t < num_workers; ++t)
    {
        workers.emplace_back(
            [&, t, last_zmm_mask]()
            {
                size_t start = t * rpw,
                       end = (t == num_workers - 1) ? rows : (t + 1) * rpw;
                size_t local_sum = 0;

                __m512i r_c[ZMM_COUNT], r_n[ZMM_COUNT];
                __m512i p_cl[ZMM_COUNT], c_cl[ZMM_COUNT], n_cl[ZMM_COUNT];

                auto fill = [&](size_t idx, __m512i *regs, __m512i *clouds)
                {
                    const uint64_t *p = &grid[idx * B];

                    _mm_prefetch((const char *)(p + 8 * B), _MM_HINT_T0);
                    for (size_t z = 0; z < ZMM_COUNT; ++z)
                    {
                        __m512i v = _mm512_loadu_si512((__m512i *)&p[z * 8]);
                        if (z == ZMM_COUNT - 1)
                            v = _mm512_and_si512(v, last_zmm_mask);
                        regs[z] = v;
                        uint64_t lc = (z > 0) ? (p[z * 8 - 1] >> 63) : 0;
                        uint64_t rc =
                            (z < ZMM_COUNT - 1) ? (p[(z + 1) * 8] & 1) : 0;
                        clouds[z] = getCloud512(v, lc, rc);
                    }
                };

                if (start > 0)
                    fill(start - 1, r_n, p_cl);
                else
                    for (size_t z = 0; z < ZMM_COUNT; ++z)
                        p_cl[z] = _mm512_setzero_si512();
                fill(start, r_c, c_cl);

                for (size_t i = start; i < end; ++i)
                {
                    if (i < rows - 1)
                        fill(i + 1, r_n, n_cl);
                    else
                        for (size_t z = 0; z < ZMM_COUNT; ++z)
                        {
                            r_n[z] = n_cl[z] = _mm512_setzero_si512();
                        }

                    process_row_blocks<0, ZMM_COUNT, B>(&grid[i * B], r_c, p_cl,
                                                        n_cl, last_zmm_mask,
                                                        local_sum);

                    for (size_t z = 0; z < ZMM_COUNT; ++z)
                    {
                        p_cl[z] = c_cl[z];
                        c_cl[z] = n_cl[z];
                        r_c[z] = r_n[z];
                    }
                }
                results[t] = local_sum;
            });
    }
    for (auto &w : workers)
        w.join();
    size_t total = 0;
    for (auto r : results)
        total += r;
    return total;
}

template <size_t B>
void run_bench(const std::string &name, size_t rows,
               String_lib::UniversalArena<64> &arena)
{
    arena.reset();
    size_t total_words = rows * B;
    uint64_t *grid = (uint64_t *)arena.alloc(total_words * sizeof(uint64_t));

    for (size_t r = 0; r < rows; ++r)
    {
        uint64_t pattern = (r % 2 == 0) ? 0x5555555555555555ULL : 0ULL;

        for (size_t b = 0; b < B; ++b)
        {
            grid[r * B + b] = pattern;
        }
    }

    size_t bit_width = B * 64;

    auto start = std::chrono::high_resolution_clock::now();

    size_t res = solveStriped<B>(grid, rows, bit_width, B);

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;
    double perf = (rows * B * 64) / diff.count() / 1e9;

    std::cout << "[" << name << "]\tBlocks: " << B << "\t| Found: " << res
              << "\t| Perf: " << perf << " GBp/s" << std::endl;
}
template <size_t B>
void run_bench_manual(const std::string &name, size_t rows, size_t bit_width,
                      String_lib::UniversalArena<64> &arena)
{
    arena.reset();
    uint64_t *grid = (uint64_t *)arena.alloc(rows * B * sizeof(uint64_t));
    std::memset(grid, 0, rows * B * sizeof(uint64_t));

    if (bit_width > B * 64)
    {
        std::cout << "Error: bit_width too large for " << B << " blocks"
                  << std::endl;
        return;
    }

    if (bit_width == 70 && B >= 2)
    {
        grid[15 * B + 1] = (1ULL << 10);
    }

    if (bit_width == 70 && B >= 2)
    {
        grid[20 * B + 1] = (1ULL << 4);
    }

    auto start = std::chrono::high_resolution_clock::now();

    size_t res = solveUniversalWorker<B>(grid, rows, bit_width, B);

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> diff = end - start;

    double eff_perf = (rows * bit_width) / diff.count() / 1e9;

    double hw_perf = (rows * B * 64) / diff.count() / 1e9;

    std::cout << "[" << name << "]\tBits: " << bit_width << " | Found: " << res
              << " | Eff_Perf: " << eff_perf << " GBp/s"
              << " | HW_Perf: " << hw_perf << " GBp/s" << std::endl;
}

class IslandEngine
{
  public:
    static size_t countIsolated(const uint64_t *grid, size_t rows,
                                size_t bit_width)
    {
        if (bit_width == 0)
            return 0;
        size_t blocks = (bit_width + 63) / 64;

        if (blocks <= 1)
            return solveUniversalWorker<1>(grid, rows, bit_width, blocks);
        if (blocks <= 2)
            return solveUniversalWorker<2>(grid, rows, bit_width, blocks);
        if (blocks <= 4)
            return solveUniversalWorker<4>(grid, rows, bit_width, blocks);
        if (blocks <= 8)
            return solveUniversalWorker<8>(grid, rows, bit_width, blocks);
        if (blocks <= 16)
            return solveUniversalWorker<16>(grid, rows, bit_width, blocks);
        if (blocks <= 32)
            return solveUniversalWorker<32>(grid, rows, bit_width, blocks);

        return dispatchLarge(grid, rows, bit_width, blocks);
    }

  private:
    static size_t dispatchLarge(const uint64_t *grid, size_t rows,
                                size_t bit_width, size_t total_blocks)
    {

        if (total_blocks <= 64)
            return solveStriped<64>(grid, rows, bit_width, total_blocks);
        if (total_blocks <= 128)
            return solveStriped<128>(grid, rows, bit_width, total_blocks);
        if (total_blocks <= 256)
            return solveStriped<256>(grid, rows, bit_width, total_blocks);

        return solveStriped<512>(grid, rows, bit_width, total_blocks);
    }
};

int main()
{
    optimize_system_for_bench();
    size_t rows = 10000000;

    String_lib::UniversalArena<64> arena(rows * 256 * 8 + 65536);

    std::cout << "--- Starting Multi-Case Benchmark ---" << std::endl;

    run_bench<1>("Small", rows, arena);
    run_bench<2>("Medium", rows, arena);
    run_bench<4>("Standard", rows, arena);
    run_bench<8>("AVX-like", rows, arena);
    run_bench<16>("Large", rows, arena);
    run_bench<32>("32", rows, arena);
    run_bench<64>("64", rows, arena);
    run_bench_manual<2>("70x70", rows, 70, arena);
    run_bench<128>("128", rows, arena);

    std::cout << "--- Benchmark Finished ---" << std::endl;

    return 0;
}
