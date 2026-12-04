// Korthil Open-Source Recovery I/O: streaming SHA-256 + chunked >2 GiB POSIX I/O.
// Zero third-party dependencies; links strictly OS libc++/libstdc++ and libc.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
#include <arm_neon.h>
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#endif

using Bytes = std::vector<uint8_t>;
static inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

static_assert(std::atomic<const char*>::is_always_lock_free);
static std::atomic<const char*> korthil_partial_output{nullptr};
static void korthil_deadline_handler(int) {
    if (const char* path = korthil_partial_output.load(std::memory_order_relaxed)) unlink(path);
    static constexpr char message[] = "Native block decoding exceeded 600 seconds\n";
    if (write(STDERR_FILENO, message, sizeof(message) - 1) < 0) {}
    _exit(2);
}

struct RecoveryDeadline {
    struct sigaction previous{};
    explicit RecoveryDeadline(const char* path) {
        struct sigaction action{};
        action.sa_handler = korthil_deadline_handler;
        sigemptyset(&action.sa_mask);
        require(sigaction(SIGALRM, &action, &previous) == 0, "Cannot install decode deadline");
        korthil_partial_output.store(path, std::memory_order_relaxed);
        alarm(600);
    }
    ~RecoveryDeadline() {
        alarm(0);
        korthil_partial_output.store(nullptr, std::memory_order_relaxed);
        sigaction(SIGALRM, &previous, nullptr);
    }
};

struct Sha256 {
    std::array<uint32_t, 8> state{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::array<uint8_t, 64> buffer{};
    size_t used = 0;
    uint64_t bytes = 0;
    static constexpr std::array<uint32_t, 64> constants{
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    void block_scalar(const uint8_t* data) {
        std::array<uint32_t, 64> w{};
        for (unsigned i = 0; i < 16; ++i)
            w[i] = (uint32_t(data[4*i]) << 24) | (uint32_t(data[4*i+1]) << 16) |
                   (uint32_t(data[4*i+2]) << 8) | data[4*i+3];
        for (unsigned i = 16; i < 64; ++i) {
            uint32_t a = w[i-15], b = w[i-2];
            w[i] = w[i-16] + (std::rotr(a, 7) ^ std::rotr(a, 18) ^ (a >> 3)) +
                   w[i-7] + (std::rotr(b, 17) ^ std::rotr(b, 19) ^ (b >> 10));
        }
        auto [a, b, c, d, e, f, g, h] = state;
        for (unsigned i = 0; i < 64; ++i) {
            uint32_t first = h + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) +
                             ((e & f) ^ (~e & g)) + constants[i] + w[i];
            uint32_t second = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) +
                              ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + first; d = c; c = b; b = a; a = first + second;
        }
        state[0]+=a; state[1]+=b; state[2]+=c; state[3]+=d;
        state[4]+=e; state[5]+=f; state[6]+=g; state[7]+=h;
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    void block(const uint8_t* data) {
        uint32x4_t abcd = vld1q_u32(state.data());
        uint32x4_t efgh = vld1q_u32(state.data() + 4);
        uint32x4_t s_abcd = abcd, s_efgh = efgh;
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 0)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(data + 48)));
        auto step4 = [&](uint32x4_t m, unsigned r) {
            uint32x4_t wk = vaddq_u32(m, vld1q_u32(constants.data() + r));
            uint32x4_t t = abcd;
            abcd = vsha256hq_u32(abcd, efgh, wk);
            efgh = vsha256h2q_u32(efgh, t, wk);
        };
        auto sched = [](uint32x4_t& a, uint32x4_t b, uint32x4_t c, uint32x4_t d) {
            a = vsha256su1q_u32(vsha256su0q_u32(a, b), c, d);
        };
        for (unsigned r = 0; r < 48; r += 16) {
            step4(m0, r + 0);  sched(m0, m1, m2, m3);
            step4(m1, r + 4);  sched(m1, m2, m3, m0);
            step4(m2, r + 8);  sched(m2, m3, m0, m1);
            step4(m3, r + 12); sched(m3, m0, m1, m2);
        }
        step4(m0, 48); step4(m1, 52); step4(m2, 56); step4(m3, 60);
        vst1q_u32(state.data(), vaddq_u32(abcd, s_abcd));
        vst1q_u32(state.data() + 4, vaddq_u32(efgh, s_efgh));
    }
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static bool cpu_has_shani() {
        static const bool ok = []() {
            unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
            if (__get_cpuid_max(0, nullptr) < 7) return false;
            __cpuid_count(7, 0, eax, ebx, ecx, edx);
            return (ebx & (1U << 29)) != 0U;
        }();
        return ok;
    }
    __attribute__((target("sha,sse4.1")))
    static void blocks_shani(uint32_t st[8], const uint8_t* data, size_t nblocks) {
        const __m128i shuf = _mm_set_epi64x(0x0c0d0e0f08090a0bULL, 0x0405060700010203ULL);
        __m128i s0 = _mm_set_epi32(int(st[0]), int(st[1]), int(st[4]), int(st[5]));
        __m128i s1 = _mm_set_epi32(int(st[2]), int(st[3]), int(st[6]), int(st[7]));
#define KORTHIL_SHA_RND4(M, R) do { \
            __m128i wk = _mm_add_epi32((M), _mm_loadu_si128(reinterpret_cast<const __m128i*>(constants.data() + (R)))); \
            s1 = _mm_sha256rnds2_epu32(s1, s0, wk); \
            wk = _mm_shuffle_epi32(wk, 0x0E); \
            s0 = _mm_sha256rnds2_epu32(s0, s1, wk); \
        } while (0)
#define KORTHIL_SHA_SCHED(A, B, C, D) do { \
            (A) = _mm_sha256msg1_epu32((A), (B)); \
            (A) = _mm_add_epi32((A), _mm_alignr_epi8((D), (C), 4)); \
            (A) = _mm_sha256msg2_epu32((A), (D)); \
        } while (0)
        for (size_t bi = 0; bi < nblocks; ++bi, data += 64) {
            __m128i save0 = s0, save1 = s1;
            __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0)),  shuf);
            __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16)), shuf);
            __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32)), shuf);
            __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48)), shuf);
            for (unsigned r = 0; r < 48; r += 16) {
                KORTHIL_SHA_RND4(m0, r + 0);  KORTHIL_SHA_SCHED(m0, m1, m2, m3);
                KORTHIL_SHA_RND4(m1, r + 4);  KORTHIL_SHA_SCHED(m1, m2, m3, m0);
                KORTHIL_SHA_RND4(m2, r + 8);  KORTHIL_SHA_SCHED(m2, m3, m0, m1);
                KORTHIL_SHA_RND4(m3, r + 12); KORTHIL_SHA_SCHED(m3, m0, m1, m2);
            }
            KORTHIL_SHA_RND4(m0, 48); KORTHIL_SHA_RND4(m1, 52); KORTHIL_SHA_RND4(m2, 56); KORTHIL_SHA_RND4(m3, 60);
            s0 = _mm_add_epi32(s0, save0);
            s1 = _mm_add_epi32(s1, save1);
        }
#undef KORTHIL_SHA_RND4
#undef KORTHIL_SHA_SCHED
        alignas(16) uint32_t t0[4], t1[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(t0), s0);
        _mm_store_si128(reinterpret_cast<__m128i*>(t1), s1);
        st[0] = t0[3]; st[1] = t0[2]; st[2] = t1[3]; st[3] = t1[2];
        st[4] = t0[1]; st[5] = t0[0]; st[6] = t1[1]; st[7] = t1[0];
    }
    void block(const uint8_t* data) {
        if (cpu_has_shani()) blocks_shani(state.data(), data, 1);
        else block_scalar(data);
    }
#else
    void block(const uint8_t* data) { block_scalar(data); }
#endif
    void update(const uint8_t* data, size_t length) {
        bytes += length;
        if (used) {
            size_t n = std::min(length, 64 - used);
            std::memcpy(buffer.data() + used, data, n);
            used += n; data += n; length -= n;
            if (used == 64) { block(buffer.data()); used = 0; }
        }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (length >= 64 && cpu_has_shani()) {
            size_t nb = length >> 6;
            blocks_shani(state.data(), data, nb);
            data += nb * 64;
            length &= 63;
        }
#endif
        while (length >= 64) { block(data); data += 64; length -= 64; }
        if (length) { std::memcpy(buffer.data(), data, length); used = length; }
    }
    void update(const Bytes& data) { update(data.data(), data.size()); }
    std::array<uint8_t, 32> finish() {
        uint64_t bits = bytes * 8;
        buffer[used++] = 0x80;
        if (used > 56) { std::fill(buffer.begin() + used, buffer.end(), 0); block(buffer.data()); used = 0; }
        std::fill(buffer.begin() + used, buffer.begin() + 56, 0);
        for (unsigned i = 0; i < 8; ++i) buffer[63 - i] = uint8_t(bits >> (8 * i));
        block(buffer.data());
        std::array<uint8_t, 32> digest{};
        for (unsigned i = 0; i < 8; ++i)
            for (unsigned j = 0; j < 4; ++j)
                digest[4*i + j] = uint8_t(state[i] >> (24 - 8 * j));
        return digest;
    }
};

struct ArchiveInput {
    int fd = -1; struct stat before{};
    explicit ArchiveInput(const char* path) {
        fd = open(path, O_RDONLY | O_NONBLOCK);
        require(fd >= 0, "Cannot open archive");
        if (fstat(fd, &before) != 0 || !S_ISREG(before.st_mode)) {
            close(fd); fd = -1; throw std::runtime_error("Expected regular archive file");
        }
    }
    ~ArchiveInput() { if (fd >= 0) close(fd); }
    void exact(uint8_t* data, size_t length) {
        while (length) {
            size_t chunk = std::min<size_t>(length, 64ULL << 20);
            ssize_t n = read(fd, data, chunk);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "Truncated archive");
            data += n; length -= size_t(n);
        }
    }
    Bytes exact(size_t n) { Bytes out(n); exact(out.data(), n); return out; }
    void end() {
        uint8_t b; ssize_t n;
        do { n = read(fd, &b, 1); } while (n < 0 && errno == EINTR);
        require(n == 0, "Trailing bytes or archive read error");
    }
    void unchanged() {
        struct stat after{};
        require(fstat(fd, &after) == 0, "Archive stat failed");
#ifdef __APPLE__
        bool same_time = before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec &&
                         before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec;
#else
        bool same_time = before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
                         before.st_mtim.tv_nsec == after.st_mtim.tv_nsec;
#endif
        require(before.st_dev == after.st_dev && before.st_ino == after.st_ino &&
                before.st_size == after.st_size && same_time, "Archive changed during recovery");
    }
};

struct AtomicOutput {
    int fd = -1; std::string temporary, destination;
    explicit AtomicOutput(const char* path) : destination(path) {
        struct stat existing{};
        int result = lstat(path, &existing);
        require(result != 0 && errno == ENOENT, "Output exists or cannot be inspected");
        auto separator = destination.rfind('/');
        std::string parent = separator == std::string::npos ? "." : destination.substr(0, separator);
        if (parent.empty()) parent = "/";
        std::string pattern = parent + "/.korthil-XXXXXX";
        std::vector<char> name(pattern.begin(), pattern.end()); name.push_back(0);
        fd = mkstemp(name.data());
        require(fd >= 0, "Cannot create temporary output");
        temporary = name.data();
    }
    ~AtomicOutput() { if (fd >= 0) close(fd); if (!temporary.empty()) unlink(temporary.c_str()); }
    void write_bytes(const uint8_t* data, size_t len) {
        size_t pos = 0;
        while (pos < len) {
            size_t chunk = std::min<size_t>(len - pos, 64ULL << 20);
            ssize_t n = write(fd, data + pos, chunk);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "Output write failed");
            pos += size_t(n);
        }
    }
    void write_bytes(const Bytes& data) { write_bytes(data.data(), data.size()); }
    void publish() {
        int result = close(fd); fd = -1;
        require(result == 0, "Output close failed");
        require(link(temporary.c_str(), destination.c_str()) == 0, "Output exists or cannot be published");
        unlink(temporary.c_str()); temporary.clear();
    }
};
