#pragma once
#pragma STDC FP_CONTRACT OFF
// Korthil Open-Source Archive Recovery Decoder (MIT Licensed).
// Bit-exact CPU decoder for standalone and fine-tune lineage .korthil archives.
// Contains decoding logic only; zero third-party dependencies.
#include "owned_io.h"
#include <cmath>
#include <map>
#include <string_view>
#include <sys/mman.h>

namespace korthil {

enum SegType : uint8_t {
    SEG_RAW            = 0,
    SEG_SPWIN3_V2      = 1,
    SEG_LINEAGE_FRC_V2 = 2,
    SEG_EXP_SM_RC      = 3,
    SEG_LINEAGE_ULP_V3 = 4,
};

enum ArchiveFlags : uint8_t {
    FLAG_NONE    = 0,
    FLAG_LINEAGE = 1,
};

static constexpr uint64_t MaxTotalBytes = 64ULL << 30;
static constexpr uint32_t MaxSegments   = 65536U;
static constexpr uint32_t RC_TOT        = 16384U;
static constexpr uint32_t RANS_TOT      = 4096U;
static constexpr uint32_t RANS_BITS     = 12U;
static constexpr uint32_t RANS_L        = 1U << 15;
static constexpr uint32_t ULP_ZRUN_NSYM = 28U;
static constexpr uint32_t ULP_DELTA_NSYM = 83U;
static constexpr int      FRC_QMAX      = 31;
static constexpr int      FRC_NSYM      = 2 * FRC_QMAX + 3;

static inline uint8_t  g8(const uint8_t* b, size_t n, size_t& p)  { require(p < n, "Short u8"); return b[p++]; }
static inline uint16_t g16(const uint8_t* b, size_t n, size_t& p) { require(n - p >= 2, "Short u16"); uint16_t x = uint16_t(b[p]) | (uint16_t(b[p+1]) << 8); p += 2; return x; }
static inline uint32_t g32(const uint8_t* b, size_t n, size_t& p) { require(n - p >= 4, "Short u32"); uint32_t x = 0; for (unsigned i = 0; i < 4; ++i) x |= uint32_t(b[p++]) << (8 * i); return x; }
static inline uint64_t g64(const uint8_t* b, size_t n, size_t& p) { require(n - p >= 8, "Short u64"); uint64_t x = 0; for (unsigned i = 0; i < 8; ++i) x |= uint64_t(b[p++]) << (8 * i); return x; }
static inline uint32_t pad32(uint32_t k) { return ((k + 31U) / 32U) * 32U; }

static inline uint32_t crc32(const uint8_t* data, size_t n) {
    static const auto table = []() {
        std::array<uint32_t, 256> a{};
        for (unsigned i = 0; i < 256; ++i) {
            uint32_t x = i;
            for (unsigned j = 0; j < 8; ++j) x = (x >> 1) ^ ((x & 1) ? 0xedb88320U : 0);
            a[i] = x;
        }
        return a;
    }();
    uint32_t c = ~0U;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ data[i]) & 255] ^ (c >> 8);
    return ~c;
}
static inline uint32_t crc32(const Bytes& d) { return crc32(d.data(), d.size()); }

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000U) == 0x7F800000U && (u & 0x007FFFFFU) != 0U)
        return uint16_t((u >> 16) | 0x0040U);
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return uint16_t(u >> 16);
}
static inline float bf16_to_f32(uint16_t w) {
    uint32_t u = uint32_t(w) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
static inline uint16_t bf16_to_ord16(uint16_t w) { return (w & 0x8000U) ? uint16_t(~w) : uint16_t(w ^ 0x8000U); }
static inline uint16_t ord16_to_bf16(uint16_t o) { return (o & 0x8000U) ? uint16_t(o ^ 0x8000U) : uint16_t(~o); }

static inline uint16_t lower_ord16_ge(float lo) {
    uint16_t o = bf16_to_ord16(f32_to_bf16_rne(lo));
    while (o > 0x0080U && bf16_to_f32(ord16_to_bf16(uint16_t(o - 1U))) >= lo) --o;
    while (o < 0xFF7FU && bf16_to_f32(ord16_to_bf16(o)) < lo) ++o;
    return o;
}
static inline uint16_t upper_ord16_le(float hi) {
    uint16_t o = bf16_to_ord16(f32_to_bf16_rne(hi));
    while (o < 0xFF7FU && bf16_to_f32(ord16_to_bf16(uint16_t(o + 1U))) <= hi) ++o;
    while (o > 0x0080U && bf16_to_f32(ord16_to_bf16(o)) > hi) --o;
    return o;
}

struct RangeDec {
    const uint8_t* ptr = nullptr;
    size_t len = 0, pos = 0;
    uint32_t range = 0xFFFFFFFFU, code = 0;
    RangeDec(const uint8_t* p, size_t n) : ptr(p), len(n) {
        require(get_byte() == 0, "RangeDec bad lead byte");
        for (int i = 0; i < 4; ++i) code = (code << 8) | get_byte();
    }
    inline uint8_t get_byte() { return (pos < len) ? ptr[pos++] : 0; }
    inline uint32_t get_freq(uint32_t tot) {
        range /= tot;
        uint32_t r = code / range;
        return (r < tot) ? r : (tot - 1U);
    }
    inline void decode_update(uint32_t start, uint32_t freq) {
        code -= start * range;
        range *= freq;
        while (range < (1U << 24)) { range <<= 8; code = (code << 8) | get_byte(); }
    }
    inline uint32_t decode_uniform(uint32_t cnt) {
        if (cnt <= 1U) return 0;
        range /= cnt;
        uint32_t v = code / range;
        if (v >= cnt) v = cnt - 1U;
        code -= v * range;
        while (range < (1U << 24)) { range <<= 8; code = (code << 8) | get_byte(); }
        return v;
    }
};

struct FreqTable {
    uint32_t nsym = 0;
    std::vector<uint16_t> freq, cdf;
    std::vector<uint8_t>  lut;
    void deserialize(const uint8_t* p, size_t n, size_t& pos, uint32_t ns) {
        nsym = ns; freq.assign(ns, 0); cdf.assign(ns + 1, 0);
        uint16_t nz = g16(p, n, pos);
        require(nz >= 1 && nz <= ns, "Bad FreqTable nz");
        uint32_t acc = 0;
        for (uint16_t k = 0; k < nz; ++k) {
            uint8_t s = g8(p, n, pos);
            uint16_t f = g16(p, n, pos);
            require(s < ns && f > 0 && freq[s] == 0, "Bad FreqTable entry");
            freq[s] = f; acc += f;
        }
        require(acc == RC_TOT, "FreqTable sum mismatch");
        acc = 0; lut.resize(RC_TOT);
        for (uint32_t i = 0; i < ns; ++i) {
            cdf[i] = uint16_t(acc);
            if (freq[i]) std::memset(lut.data() + acc, uint8_t(i), freq[i]);
            acc += freq[i];
        }
        cdf[ns] = uint16_t(acc);
    }
    inline uint32_t decode_sym(RangeDec& dec) const {
        uint32_t f = dec.get_freq(RC_TOT);
        uint32_t s = lut[f];
        dec.decode_update(cdf[s], freq[s]);
        return s;
    }
};

static inline uint16_t decode_residual_bf16(RangeDec& dec, const FreqTable& qtab, const FreqTable& ztab,
                                            const FreqTable& etab, float xhat, float st) {
    uint32_t sym = qtab.decode_sym(dec);
    if (sym == 0U) return f32_to_bf16_rne(xhat);
    if (sym == uint32_t(FRC_NSYM - 1)) {
        uint8_t exp_b = uint8_t(etab.decode_sym(dec));
        uint8_t sm = uint8_t(dec.decode_uniform(256U));
        return uint16_t(((uint16_t(sm & 0x80U)) << 8) | (uint16_t(exp_b) << 7) | uint16_t(sm & 0x7FU));
    }
    int q = int(sym) - 1 - FRC_QMAX;
    float lo = std::fmaf(float(q) - 0.5f, st, xhat);
    float hi = std::fmaf(float(q) + 0.5f, st, xhat);
    if ((lo > 0.0f && hi > 0.0f) || (lo < 0.0f && hi < 0.0f)) {
        uint16_t o_lo = lower_ord16_ge(lo);
        uint16_t o_hi = upper_ord16_le(hi);
        uint32_t idx = dec.decode_uniform(uint32_t(o_hi - o_lo) + 1U);
        return ord16_to_bf16(uint16_t(o_lo + idx));
    }
    float mabs = std::max(std::abs(lo), std::abs(hi));
    uint16_t wmax = f32_to_bf16_rne(mabs);
    uint8_t emax = uint8_t((wmax >> 7) & 0xFFU);
    uint8_t mmax = uint8_t(wmax & 0x7FU);
    uint8_t edelta = uint8_t(ztab.decode_sym(dec));
    require(edelta <= emax, "Residual edelta OOB");
    uint8_t exp_b = uint8_t(emax - edelta);
    uint32_t sign = dec.decode_uniform(2U);
    uint32_t mant = dec.decode_uniform((exp_b == emax) ? (uint32_t(mmax) + 1U) : 128U);
    return uint16_t((sign << 15) | (uint32_t(exp_b) << 7) | mant);
}

static Bytes decode_exp_sm_rc(const uint8_t* par, size_t plen, uint64_t expected_orig) {
    require((expected_orig & 1ULL) == 0, "EXP_SM odd bytes");
    size_t N = size_t(expected_orig / 2), pos = 0;
    FreqTable etab; etab.deserialize(par, plen, pos, 256);
    uint32_t rc_len = g32(par, plen, pos);
    require(pos + rc_len + N == plen, "EXP_SM size mismatch");
    RangeDec dec(par + pos, rc_len); pos += rc_len;
    const uint8_t* sm_ptr = par + pos;
    Bytes out(static_cast<size_t>(expected_orig));
    for (size_t i = 0; i < N; ++i) {
        uint8_t e = uint8_t(etab.decode_sym(dec));
        uint8_t sm = sm_ptr[i];
        uint16_t w = uint16_t((uint16_t(sm & 0x80U) << 8) | (uint16_t(e) << 7) | uint16_t(sm & 0x7FU));
        out[2 * i] = uint8_t(w); out[2 * i + 1] = uint8_t(w >> 8);
    }
    return out;
}

static Bytes decode_lineage_frc_v2(const uint8_t* par, size_t plen, const uint8_t* base_raw, uint64_t expected_orig) {
    require((expected_orig & 1ULL) == 0 && base_raw != nullptr, "Lineage bad args");
    size_t N = size_t(expected_orig / 2), pos = 0;
    uint8_t mode = g8(par, plen, pos);
    uint32_t M = g32(par, plen, pos), K = g32(par, plen, pos);
    require(uint64_t(M) * uint64_t(K) == N, "Lineage shape mismatch");
    std::vector<float> steps;
    if (mode == 0) {
        steps.push_back(bf16_to_f32(g16(par, plen, pos)));
    } else {
        require(mode == 1, "Lineage bad mode");
        steps.resize(M);
        for (uint32_t r = 0; r < M; ++r) steps[r] = bf16_to_f32(g16(par, plen, pos));
    }
    FreqTable qtab, ztab, etab;
    qtab.deserialize(par, plen, pos, FRC_NSYM);
    ztab.deserialize(par, plen, pos, 256);
    etab.deserialize(par, plen, pos, 256);
    uint32_t rc_len = g32(par, plen, pos);
    require(pos + rc_len == plen, "Lineage rc_len mismatch");
    RangeDec dec(par + pos, rc_len);
    Bytes out(static_cast<size_t>(expected_orig));
    for (uint32_t r = 0; r < M; ++r) {
        float st = (mode == 0) ? steps[0] : steps[r];
        for (uint32_t k = 0; k < K; ++k) {
            size_t i = size_t(r) * K + k;
            uint16_t wb = uint16_t(base_raw[2 * i]) | (uint16_t(base_raw[2 * i + 1]) << 8);
            uint16_t wt = decode_residual_bf16(dec, qtab, ztab, etab, bf16_to_f32(wb), st);
            out[2 * i] = uint8_t(wt); out[2 * i + 1] = uint8_t(wt >> 8);
        }
    }
    return out;
}

struct RansFreqTable {
    uint32_t nsym = 0;
    std::vector<uint16_t> freq, cdf;
    std::vector<uint8_t>  lut;
    void deserialize(const uint8_t* p, size_t n, size_t& pos, uint32_t ns) {
        nsym = ns; freq.assign(ns, 0); cdf.assign(ns + 1, 0);
        uint16_t nz = g16(p, n, pos);
        require(nz >= 1 && nz <= ns, "Bad RansFreqTable nz");
        uint32_t acc = 0;
        for (uint16_t k = 0; k < nz; ++k) {
            uint8_t s = g8(p, n, pos);
            uint16_t f = g16(p, n, pos);
            require(s < ns && f > 0 && freq[s] == 0, "Bad RansFreqTable entry");
            freq[s] = f; acc += f;
        }
        require(acc == RANS_TOT, "RansFreqTable sum mismatch");
        acc = 0; lut.resize(RANS_TOT);
        for (uint32_t i = 0; i < ns; ++i) {
            cdf[i] = uint16_t(acc);
            if (freq[i]) std::memset(lut.data() + acc, uint8_t(i), freq[i]);
            acc += freq[i];
        }
        cdf[ns] = uint16_t(acc);
    }
};

struct RansDec {
    const uint16_t* ptr = nullptr;
    uint32_t len = 0, pos = 0, state = 0;
    RansDec(const uint16_t* p, uint32_t n_words) : ptr(p), len(n_words) {
        require(n_words >= 2U, "RansDec short stream");
        state = (uint32_t(p[0]) << 16) | uint32_t(p[1]);
        pos = 2;
    }
    inline uint16_t get_word() { return (pos < len) ? ptr[pos++] : 0U; }
    inline uint32_t get_sym(const RansFreqTable& tab) {
        uint32_t slot = state & (RANS_TOT - 1U);
        uint32_t s = tab.lut[slot];
        state = uint32_t(tab.freq[s]) * (state >> RANS_BITS) + (slot - uint32_t(tab.cdf[s]));
        if (state < RANS_L) state = (state << 16) | uint32_t(get_word());
        return s;
    }
    inline uint32_t get_bits(uint32_t bits) {
        if (bits == 0U) return 0U;
        uint32_t val = state & ((1U << bits) - 1U);
        state >>= bits;
        if (state < RANS_L) state = (state << 16) | uint32_t(get_word());
        return val;
    }
};

static inline void decode_ulp_v3_stripe(const uint8_t* sp, size_t slen,
                                        const uint8_t* base_raw, uint8_t* out_raw,
                                        uint32_t expected_count) {
    size_t pos = 0;
    uint32_t count = g32(sp, slen, pos);
    require(count == expected_count && count > 0U, "ULP v3 stripe count mismatch");
    uint8_t all_zero = g8(sp, slen, pos);
    if (all_zero == 1U) {
        require(pos == slen, "ULP v3 all_zero trailing bytes");
        std::memcpy(out_raw, base_raw, size_t(count) * 2);
        return;
    }
    require(all_zero == 0U, "ULP v3 bad all_zero flag");
    RansFreqTable ztab, dtab;
    ztab.deserialize(sp, slen, pos, ULP_ZRUN_NSYM);
    dtab.deserialize(sp, slen, pos, ULP_DELTA_NSYM);
    uint32_t n_words = g32(sp, slen, pos);
    require(n_words >= 2U && pos + size_t(n_words) * 2 == slen, "ULP v3 words size mismatch");

    std::vector<uint16_t> wbuf;
    const uint16_t* wptr = nullptr;
    if ((reinterpret_cast<uintptr_t>(sp + pos) & 1U) == 0U) {
        wptr = reinterpret_cast<const uint16_t*>(sp + pos);
    } else {
        wbuf.resize(n_words);
        std::memcpy(wbuf.data(), sp + pos, size_t(n_words) * 2);
        wptr = wbuf.data();
    }
    RansDec dec(wptr, n_words);

    uint32_t i = 0;
    while (i < count) {
        uint32_t zs = dec.get_sym(ztab);
        if (zs == 27U) {
            require(count - i >= 32768U, "ULP v3 zrun32k OOB");
            std::memcpy(out_raw + size_t(i) * 2, base_raw + size_t(i) * 2, 32768U * 2);
            i += 32768U;
            continue;
        }
        uint32_t run = (zs < 16U) ? zs : ((1U << (zs - 12U)) + dec.get_bits(zs - 12U));
        require(run <= count - i, "ULP v3 zrun OOB");
        if (run > 0U) {
            std::memcpy(out_raw + size_t(i) * 2, base_raw + size_t(i) * 2, size_t(run) * 2);
            i += run;
        }
        if (i == count) break;

        uint32_t ds = dec.get_sym(dtab);
        int16_t d = 0;
        if (ds < 31U) d = int16_t(ds + 1U);
        else if (ds < 62U) d = int16_t(-int32_t(ds - 30U));
        else if (ds < 82U) {
            uint32_t off = ds - 62U;
            uint32_t k = 5U + (off >> 1);
            uint32_t mag = (1U << k) + dec.get_bits(k);
            d = (off & 1U) ? int16_t(-int32_t(mag)) : int16_t(mag);
        } else {
            require(ds == 82U, "ULP v3 bad dsym");
            d = int16_t(-32768);
        }
        uint16_t wb = uint16_t(base_raw[size_t(i) * 2]) | (uint16_t(base_raw[size_t(i) * 2 + 1]) << 8);
        uint16_t wt = ord16_to_bf16(uint16_t(bf16_to_ord16(wb) + uint16_t(d)));
        out_raw[size_t(i) * 2]     = uint8_t(wt);
        out_raw[size_t(i) * 2 + 1] = uint8_t(wt >> 8);
        ++i;
    }
}

static Bytes decode_lineage_ulp_v3(const uint8_t* par, size_t plen, const uint8_t* base_raw, uint64_t expected_orig) {
    require((expected_orig & 1ULL) == 0 && base_raw != nullptr, "ULP v3 bad args");
    uint64_t expected_n = expected_orig / 2ULL;
    size_t pos = 0;
    require(g8(par, plen, pos) == 0U, "ULP v3 unsupported flags");
    uint64_t n_elems = g64(par, plen, pos);
    require(n_elems == expected_n && n_elems > 0ULL, "ULP v3 n_elems mismatch");
    uint32_t n_stripes = g32(par, plen, pos);
    require(n_stripes >= 1U && n_stripes <= 65536U, "ULP v3 bad n_stripes");
    require(plen - pos >= size_t(n_stripes) * 4, "ULP v3 truncated lens");
    std::vector<uint32_t> slens(n_stripes);
    uint64_t total_sl = 0;
    for (uint32_t s = 0; s < n_stripes; ++s) {
        slens[s] = g32(par, plen, pos);
        require(slens[s] >= 5U, "ULP v3 short stripe");
        total_sl += slens[s];
    }
    require(pos + total_sl == plen, "ULP v3 payload length mismatch");
    Bytes out(static_cast<size_t>(expected_orig));
    uint64_t elem_cursor = 0;
    for (uint32_t s = 0; s < n_stripes; ++s) {
        const uint8_t* sp = par + pos;
        size_t tp = 0;
        uint32_t cnt = g32(sp, slens[s], tp);
        require(cnt > 0U && elem_cursor <= n_elems && cnt <= n_elems - elem_cursor, "ULP v3 stripe overflow");
        decode_ulp_v3_stripe(sp, slens[s], base_raw + elem_cursor * 2ULL, out.data() + elem_cursor * 2ULL, cnt);
        elem_cursor += cnt;
        pos += slens[s];
    }
    require(elem_cursor == n_elems, "ULP v3 stripe elem sum mismatch");
    return out;
}

static inline void split_k_chunks(uint32_t k_pad, uint32_t& n256, uint32_t& h128, uint32_t& h64, uint32_t& h32) {
    n256 = k_pad / 256U; uint32_t rem = k_pad & 255U;
    h128 = (rem >= 128U) ? 1U : 0U; rem -= h128 * 128U;
    h64  = (rem >=  64U) ? 1U : 0U; rem -= h64  *  64U;
    h32  = (rem >=  32U) ? 1U : 0U;
}

static Bytes decode_spwin3_v2_payload(const uint8_t* par, size_t plen, uint64_t expected_orig) {
    size_t p = 0;
    uint32_t M = g32(par, plen, p), K = g32(par, plen, p);
    require(M >= 1 && K >= 1 && K <= 65535U && uint64_t(M) * uint64_t(K) * 2ULL == expected_orig, "SPWIN3v2 shape mismatch");
    uint8_t base_exp = g8(par, plen, p);
    require(base_exp >= 1 && base_exp <= 247, "SPWIN3v2 invalid base_exp");
    uint32_t total_esc = g32(par, plen, p);
    uint32_t K_pad = pad32(K), row_ex3_u32 = (K_pad / 32U) * 3U;
    size_t off_b = size_t(M + 1U) * 4, sm_b = size_t(M) * K_pad;
    size_t ex3_b = size_t(M) * row_ex3_u32 * 4, esc_b = ((size_t(total_esc) * 3 + 3) / 4) * 4;
    require(plen - p == off_b + sm_b + ex3_b + esc_b, "SPWIN3v2 payload size mismatch");

    const uint8_t* off_ptr = par + p; p += off_b;
    const uint8_t* sm_ptr  = par + p; p += sm_b;
    const uint8_t* ex3_ptr = par + p; p += ex3_b;
    const uint8_t* esc_ptr = par + p;

    auto rd32 = [](const uint8_t* q) { return uint32_t(q[0]) | (uint32_t(q[1]) << 8) | (uint32_t(q[2]) << 16) | (uint32_t(q[3]) << 24); };
    require(rd32(off_ptr) == 0 && rd32(off_ptr + size_t(M) * 4) == total_esc, "SPWIN3v2 esc_off bad");

    Bytes out(static_cast<size_t>(expected_orig));
    uint32_t n256, h128, h64, h32; split_k_chunks(K_pad, n256, h128, h64, h32);
    auto emit_w = [&](uint8_t* r_out, const uint8_t* r_sm, uint32_t col, uint32_t code) {
        if (col < K) {
            uint8_t sm = r_sm[col];
            uint16_t w = (uint16_t(sm & 0x80U) << 8) | (uint16_t(base_exp + code) << 7) | uint16_t(sm & 0x7FU);
            r_out[2 * col] = uint8_t(w); r_out[2 * col + 1] = uint8_t(w >> 8);
        }
    };

    for (uint32_t r = 0; r < M; ++r) {
        uint32_t eb = rd32(off_ptr + size_t(r) * 4), ee = rd32(off_ptr + size_t(r + 1U) * 4);
        require(eb <= ee && ee <= total_esc, "SPWIN3v2 esc_off monotonic");
        const uint8_t* r_sm  = sm_ptr + size_t(r) * K_pad;
        const uint8_t* r_ex3 = ex3_ptr + size_t(r) * row_ex3_u32 * 4;
        uint8_t* r_out = out.data() + size_t(r) * K * 2;
        size_t ex_byte = 0; uint32_t cbase = 0;

        for (uint32_t c = 0; c < n256; ++c) {
            const uint8_t* cex = r_ex3 + ex_byte; ex_byte += 96;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t b = lane * 3U;
                uint32_t e24 = uint32_t(cex[b]) | (uint32_t(cex[b+1]) << 8) | (uint32_t(cex[b+2]) << 16);
                for (uint32_t j = 0; j < 8; ++j) emit_w(r_out, r_sm, cbase + lane * 8U + j, (e24 >> (3U * j)) & 7U);
            }
            cbase += 256U;
        }
        if (h128) {
            const uint8_t* cex = r_ex3 + ex_byte; ex_byte += 48;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t bit = lane * 12U, wi = bit >> 5, sh = bit & 31U;
                uint32_t cur = rd32(cex + wi * 4), nxt = (wi + 1 < 12) ? rd32(cex + (wi + 1) * 4) : 0U;
                uint32_t e12 = (sh <= 20U) ? (cur >> sh) : ((cur >> sh) | (nxt << (32U - sh)));
                for (uint32_t j = 0; j < 4; ++j) emit_w(r_out, r_sm, cbase + lane * 4U + j, (e12 >> (3U * j)) & 7U);
            }
            cbase += 128U;
        }
        if (h64) {
            const uint8_t* cex = r_ex3 + ex_byte; ex_byte += 24;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t bit = lane * 6U, wi = bit >> 5, sh = bit & 31U;
                uint32_t cur = rd32(cex + wi * 4), nxt = (wi + 1 < 6) ? rd32(cex + (wi + 1) * 4) : 0U;
                uint32_t e6 = (sh <= 26U) ? (cur >> sh) : ((cur >> sh) | (nxt << (32U - sh)));
                emit_w(r_out, r_sm, cbase + lane * 2U + 0, e6 & 7U);
                emit_w(r_out, r_sm, cbase + lane * 2U + 1, (e6 >> 3) & 7U);
            }
            cbase += 64U;
        }
        if (h32) {
            const uint8_t* cex = r_ex3 + ex_byte;
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t bit = lane * 3U, wi = bit >> 5, sh = bit & 31U;
                uint32_t cur = rd32(cex + wi * 4), nxt = (wi + 1 < 3) ? rd32(cex + (wi + 1) * 4) : 0U;
                uint32_t e3 = (sh <= 29U) ? (cur >> sh) : ((cur >> sh) | (nxt << (32U - sh)));
                emit_w(r_out, r_sm, cbase + lane, e3 & 7U);
            }
        }
        for (uint32_t q = eb; q < ee; ++q) {
            size_t qb = size_t(q) * 3;
            uint32_t col = uint32_t(esc_ptr[qb]) | (uint32_t(esc_ptr[qb + 1]) << 8);
            uint8_t texp = esc_ptr[qb + 2];
            require(col < K, "SPWIN3v2 escape col OOB");
            uint8_t sm = r_sm[col];
            uint16_t w = (uint16_t(sm & 0x80U) << 8) | (uint16_t(texp) << 7) | uint16_t(sm & 0x7FU);
            r_out[2 * col] = uint8_t(w); r_out[2 * col + 1] = uint8_t(w >> 8);
        }
    }
    return out;
}

struct StTensorInfo {
    std::string name, dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0, end = 0;
};

static bool parse_safetensors(const uint8_t* data, size_t size, uint64_t& data_start, std::vector<StTensorInfo>& out) {
    if (size < 16) return false;
    uint64_t hlen = 0;
    for (unsigned i = 0; i < 8; ++i) hlen |= uint64_t(data[i]) << (8 * i);
    if (hlen < 2 || hlen > (64ULL << 20) || 8 + hlen > size || data[8] != '{') return false;
    data_start = 8 + hlen;
    uint64_t data_len = size - data_start;
    std::string_view js(reinterpret_cast<const char*>(data + 8), size_t(hlen));
    size_t p = 0;
    auto sw = [&]() { while (p < js.size() && (js[p]==' '||js[p]=='\t'||js[p]=='\r'||js[p]=='\n')) ++p; };
    auto ps = [&](std::string& s) -> bool {
        sw(); if (p >= js.size() || js[p] != '"') return false; ++p; s.clear();
        while (p < js.size() && js[p] != '"') { if (js[p]=='\\' && p+1<js.size()) { s.push_back(js[p+1]); p+=2; } else s.push_back(js[p++]); }
        if (p >= js.size()) return false; ++p; return true;
    };
    auto pu = [&](uint64_t& v) -> bool {
        sw(); if (p >= js.size() || js[p]<'0' || js[p]>'9') return false;
        v = 0; while (p < js.size() && js[p]>='0' && js[p]<='9') v = v*10 + uint64_t(js[p++]-'0'); return true;
    };
    auto sk = [&](auto& self) -> bool {
        sw(); if (p >= js.size()) return false;
        if (js[p] == '"') { std::string t; return ps(t); }
        if (js[p] == '{') { ++p; sw(); if (p<js.size() && js[p]=='}') { ++p; return true; }
            while (true) { std::string k; if (!ps(k)) return false; sw(); if (p>=js.size()||js[p]!=':') return false; ++p;
                if (!self(self)) return false; sw(); if (p<js.size()&&js[p]==','){++p;continue;} if (p<js.size()&&js[p]=='}'){++p;return true;} return false; } }
        if (js[p] == '[') { ++p; sw(); if (p<js.size() && js[p]==']') { ++p; return true; }
            while (true) { if (!self(self)) return false; sw(); if (p<js.size()&&js[p]==','){++p;continue;} if (p<js.size()&&js[p]==']'){++p;return true;} return false; } }
        while (p<js.size() && js[p]!=',' && js[p]!='}' && js[p]!=']' && js[p]!=' ' && js[p]!='\n' && js[p]!='\r' && js[p]!='\t') ++p;
        return true;
    };
    sw(); if (p>=js.size()||js[p]!='{') return false; ++p; sw(); out.clear();
    while (p < js.size()) {
        std::string key; if (!ps(key)) return false; sw(); if (p>=js.size()||js[p]!=':') return false; ++p;
        if (key == "__metadata__") { if (!sk(sk)) return false; }
        else {
            sw(); if (p>=js.size()||js[p]!='{') return false; ++p; StTensorInfo t; t.name = key;
            while (true) {
                std::string fk; if (!ps(fk)) return false; sw(); if (p>=js.size()||js[p]!=':') return false; ++p;
                if (fk == "dtype") { if (!ps(t.dtype)) return false; }
                else if (fk == "shape") { sw(); if (p>=js.size()||js[p]!='[') return false; ++p; sw();
                    if (p<js.size()&&js[p]!=']') while (true) { uint64_t d=0; if (!pu(d)) return false; t.shape.push_back(d); sw(); if (p<js.size()&&js[p]==','){++p;continue;} if (p<js.size()&&js[p]==']') break; return false; }
                    if (p>=js.size()||js[p]!=']') return false; ++p; }
                else if (fk == "data_offsets") { sw(); if (p>=js.size()||js[p]!='[') return false; ++p; if (!pu(t.begin)) return false; sw(); if (p>=js.size()||js[p]!=',') return false; ++p; if (!pu(t.end)) return false; sw(); if (p>=js.size()||js[p]!=']') return false; ++p; }
                else if (!sk(sk)) return false;
                sw(); if (p<js.size()&&js[p]==','){++p;continue;} if (p<js.size()&&js[p]=='}'){++p;break;} return false;
            }
            if (t.end > data_len) return false; out.push_back(std::move(t));
        }
        sw(); if (p<js.size()&&js[p]==','){++p;continue;} if (p<js.size()&&js[p]=='}'){++p;break;} return false;
    }
    std::sort(out.begin(), out.end(), [](const StTensorInfo& a, const StTensorInfo& b) { return a.begin < b.begin; });
    for (size_t i = 1; i < out.size(); ++i) if (out[i].begin < out[i - 1].end) return false;
    return !out.empty();
}

static void recover_korthil_file(const char* archive_path, const char* output_path, const char* base_path = nullptr) {
    ArchiveInput in(archive_path);
    Bytes hdr = in.exact(50);
    require(hdr[0]=='P' && hdr[1]=='P' && hdr[2]=='2' && hdr[3]=='6', "Invalid Korthil archive magic");
    require(hdr[4]==1 && (hdr[5]==FLAG_NONE || hdr[5]==FLAG_LINEAGE), "Unsupported archive version/flags");
    bool is_lineage = (hdr[5] == FLAG_LINEAGE);
    size_t hp = 6;
    uint64_t orig_total = g64(hdr.data(), hdr.size(), hp);
    require(orig_total <= MaxTotalBytes, "Archive exceeds 64 GiB cap");
    std::array<uint8_t, 32> expected_sha{};
    std::memcpy(expected_sha.data(), hdr.data() + 14, 32);
    hp = 46;
    uint32_t nsegs = g32(hdr.data(), hdr.size(), hp);
    require(nsegs >= 1 && nsegs <= MaxSegments, "Invalid segment count");

    void* base_mapped = nullptr;
    size_t base_fsz = 0;
    uint64_t base_ds = 0;
    std::map<std::string, StTensorInfo> base_map;
    struct BaseUnmapGuard {
        void*& p; size_t& sz;
        ~BaseUnmapGuard() { if (p && p != MAP_FAILED) munmap(p, sz); }
    } base_guard{base_mapped, base_fsz};

    if (is_lineage) {
        Bytes bsha_bytes = in.exact(32);
        std::array<uint8_t, 32> expected_base_sha{};
        std::memcpy(expected_base_sha.data(), bsha_bytes.data(), 32);
        require(base_path != nullptr && base_path[0] != '\0', "Lineage archive requires --base <base.safetensors>");
        int bfd = open(base_path, O_RDONLY);
        require(bfd >= 0, "Cannot open lineage base file");
        struct stat bst{};
        require(fstat(bfd, &bst) == 0 && bst.st_size > 0, "Cannot stat lineage base file");
        base_fsz = size_t(bst.st_size);
        base_mapped = mmap(nullptr, base_fsz, PROT_READ, MAP_PRIVATE, bfd, 0);
        close(bfd);
        require(base_mapped != MAP_FAILED, "Cannot mmap lineage base file");
        const uint8_t* bdata = static_cast<const uint8_t*>(base_mapped);
        Sha256 bsha; bsha.update(bdata, base_fsz);
        require(bsha.finish() == expected_base_sha, "Lineage base SHA-256 mismatch");
        std::vector<StTensorInfo> bts;
        require(parse_safetensors(bdata, base_fsz, base_ds, bts), "Invalid lineage base safetensors");
        for (auto& t : bts) base_map[t.name] = std::move(t);
    }

    AtomicOutput out(output_path);
    RecoveryDeadline deadline(out.temporary.c_str());
    Sha256 sha;
    uint64_t sum_orig = 0;

    for (uint32_t s = 0; s < nsegs; ++s) {
        Bytes sh = in.exact(15); size_t sp = 0;
        uint8_t stype = g8(sh.data(), sh.size(), sp);
        uint64_t ob   = g64(sh.data(), sh.size(), sp);
        uint32_t crc  = g32(sh.data(), sh.size(), sp);
        uint16_t nlen = g16(sh.data(), sh.size(), sp);
        require(ob <= MaxTotalBytes && sum_orig <= MaxTotalBytes - ob, "Segment size overflow");
        std::string sname;
        if (nlen) { Bytes nb = in.exact(nlen); sname.assign(reinterpret_cast<const char*>(nb.data()), nb.size()); }
        Bytes plb = in.exact(8); size_t pp = 0;
        uint64_t plen = g64(plb.data(), plb.size(), pp);
        require(plen <= MaxTotalBytes, "Segment payload too large");
        Bytes payload = in.exact(size_t(plen));

        Bytes restored;
        if (stype == SEG_RAW) {
            require(plen == ob, "SEG_RAW size mismatch");
            restored = std::move(payload);
        } else if (stype == SEG_SPWIN3_V2) {
            restored = decode_spwin3_v2_payload(payload.data(), payload.size(), ob);
        } else if (stype == SEG_EXP_SM_RC) {
            restored = decode_exp_sm_rc(payload.data(), payload.size(), ob);
        } else if (stype == SEG_LINEAGE_FRC_V2 || stype == SEG_LINEAGE_ULP_V3) {
            require(is_lineage, "Lineage segment in standalone archive");
            auto it = base_map.find(sname);
            require(it != base_map.end() && (it->second.end - it->second.begin) == ob, "Missing base tensor");
            const uint8_t* base_ptr = static_cast<const uint8_t*>(base_mapped) + base_ds + it->second.begin;
            restored = (stype == SEG_LINEAGE_ULP_V3)
                           ? decode_lineage_ulp_v3(payload.data(), payload.size(), base_ptr, ob)
                           : decode_lineage_frc_v2(payload.data(), payload.size(), base_ptr, ob);
        } else {
            throw std::runtime_error("Unknown archive segment type");
        }
        require(restored.size() == ob && crc32(restored) == crc, "Segment CRC32 mismatch");
        sha.update(restored);
        if (!restored.empty()) out.write_bytes(restored);
        sum_orig += ob;
    }
    in.end();
    in.unchanged();
    require(sum_orig == orig_total, "Total orig bytes mismatch");
    require(sha.finish() == expected_sha, "Whole-file SHA-256 mismatch");
    out.publish();
}

} // namespace korthil
