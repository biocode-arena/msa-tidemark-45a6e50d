// Tidemark - pair hidden Markov model in odds form, row-wise and vectorised.
//
// States: M (residues matched), X1/X2 (short/long run of x residues opposite a
// gap), Y1/Y2 likewise.  X may be followed directly by Y, which models stretches
// where both chains are present but not comparable.  Terminal overhangs have
// their own cheap cost, on one or both chains, so the same recursion covers
// global, overlap and local alignment.  Matrices are indexed from 1; row and
// column 0 are the empty prefix.
#include "pair_hmm.h"
#include <algorithm>
#include <cmath>
#include <cstring>

typedef float V8 __attribute__((vector_size(32)));
typedef int32_t I8 __attribute__((vector_size(32)));
typedef float V8u __attribute__((vector_size(32), aligned(4)));
static inline V8 ld(const float* p) { return *(const V8u*)p; }
static inline void st(float* p, V8 v) { *(V8u*)p = v; }
static inline V8 all(float x) { return V8{x, x, x, x, x, x, x, x}; }

static inline V8 vexp(V8 x) {                     // relative error about 1e-7*2^3
    x = x < all(-80.f) ? all(-80.f) : x;
    x = x > all(80.f) ? all(80.f) : x;
    V8 t = x * all(1.44269504f);
    V8 r = t + all(12582912.f);                   // round to nearest integer
    I8 n = (I8)r - 0x4B400000;
    V8 f = (t - (r - all(12582912.f))) * all(0.69314718f);
    V8 p = all(1.f / 720);
    p = p * f + all(1.f / 120); p = p * f + all(1.f / 24); p = p * f + all(1.f / 6);
    p = p * f + all(.5f); p = p * f + all(1.f); p = p * f + all(1.f);
    return p * (V8)((n + 127) << 23);
}
static inline V8 vlog(V8 x) {
    I8 b = (I8)x;
    I8 e = (b - 0x3F3504F3) >> 23;
    V8 m = (V8)(b - (e << 23)) - all(1.f);        // m in [sqrt(.5)-1, sqrt(2)-1]
    V8 s = m / (m + all(2.f)), z = s * s;         // atanh series
    V8 p = all(2.f / 9); p = p * z + all(2.f / 7); p = p * z + all(2.f / 5); p = p * z + all(2.f / 3); p = p * z + all(2.f);
    return s * p + __builtin_convertvector(e, V8) * all(0.69314718f);
}

SparseMap transpose(const SparseMap& m, int cols) {
    SparseMap t;
    t.start.assign(cols + 1, 0);
    t.col.resize(m.col.size());
    t.val.resize(m.val.size());
    for (uint32_t c : m.col) t.start[c + 1]++;
    for (int c = 0; c < cols; c++) t.start[c + 1] += t.start[c];
    std::vector<uint32_t> at(t.start.begin(), t.start.end() - 1);
    for (int i = 0; i < m.rows(); i++)
        for (uint32_t k = m.start[i]; k < m.start[i + 1]; k++) {
            uint32_t w = at[m.col[k]]++;
            t.col[w] = i;
            t.val[w] = m.val[k];
        }
    return t;
}

// Geometric carry along a row, for the short and the long gap state together so
// that their dependency chains overlap.
struct Ramp {
    V8 a1, a2, a4, up, down;
    explicit Ramp(float e) {
        const float e2 = e * e, e4 = e2 * e2;
        a1 = all(e); a2 = all(e2); a4 = all(e4);
        up = V8{e, e2, e2 * e, e4, e4 * e, e4 * e2, e4 * e2 * e, e4 * e4};
        down = V8{e4 * e4, e4 * e2 * e, e4 * e2, e4 * e, e4, e2 * e, e2, e};
    }
    V8 right(V8 x) const {
        const V8 zero = all(0.f);
        x += a1 * __builtin_shuffle(x, zero, I8{8, 0, 1, 2, 3, 4, 5, 6});
        x += a2 * __builtin_shuffle(x, zero, I8{8, 9, 0, 1, 2, 3, 4, 5});
        return x + a4 * __builtin_shuffle(x, zero, I8{8, 9, 10, 11, 0, 1, 2, 3});
    }
    V8 left(V8 x) const {
        const V8 zero = all(0.f);
        x += a1 * __builtin_shuffle(x, zero, I8{1, 2, 3, 4, 5, 6, 7, 8});
        x += a2 * __builtin_shuffle(x, zero, I8{2, 3, 4, 5, 6, 7, 8, 9});
        return x + a4 * __builtin_shuffle(x, zero, I8{4, 5, 6, 7, 8, 9, 10, 11});
    }
};
static inline V8 last_lane(V8 x) { return __builtin_shuffle(x, I8{7, 7, 7, 7, 7, 7, 7, 7}); }
static inline V8 first_lane(V8 x) { return __builtin_shuffle(x, I8{0, 0, 0, 0, 0, 0, 0, 0}); }

static float rescale(float** arr, int n_arr, int width, float top, int& shift) {
    // keep the row maximum near one; powers of two are exact
    if (top <= 0 || (top < 1.6e7f && top > 6e-8f)) return 1.f;
    int e; std::frexp(top, &e);
    float f = std::ldexp(1.f, -e);
    for (int a = 0; a < n_arr; a++) for (int j = 0; j < width; j += 8) st(arr[a] + j, ld(arr[a] + j) * all(f));
    shift += e;
    return f;
}

namespace {
// Row buffers and exponentiated costs shared by both passes.
struct Lines {
    float *pm, *px1, *px2, *py1, *py2, *cm, *cx1, *cx2, *cy1, *cy2, *em, *insy, *insy_next, *lead, *trail;
    float both, o1, e1, o2, e2, c1, c2;
    double topen, text;
    Lines(Workspace& ws, int ly, int stride, const GapModel& g, const float* loop_y) {
        const size_t pad = stride + 24;
        ws.lines.assign(pad * 15, 0.f);
        float** slot[15] = {&pm, &px1, &px2, &py1, &py2, &cm, &cx1, &cx2, &cy1, &cy2, &em, &insy, &insy_next, &lead, &trail};
        for (int k = 0; k < 15; k++) *slot[k] = ws.lines.data() + pad * k + 8;
        for (int j = 0; j <= ly; j++) {
            lead[j] = j ? std::exp(g.tail_open + g.tail_ext * j) : 1.f;              // j residues of y before the first match
            trail[j] = j < ly ? std::exp(g.tail_open + g.tail_ext * (ly - j)) : 1.f; // and after the last one
            insy[j] = j ? loop_y[j - 1] : 1.f;                                       // factor for gap edges touching residue j
        }
        for (int j = 0; j < ly; j++) insy_next[j] = insy[j + 1];
        both = std::exp(g.both); o1 = std::exp(g.open1); e1 = std::exp(g.ext1); o2 = std::exp(g.open2); e2 = std::exp(g.ext2);
        c1 = std::exp(g.cross1); c2 = std::exp(g.cross2);
        topen = g.tail_open; text = g.tail_ext;
    }
    double tail_x(int k) const { return k ? std::exp(topen + text * k) : 1.0; }
    void advance() { std::swap(pm, cm); std::swap(px1, cx1); std::swap(px2, cx2); std::swap(py1, cy1); std::swap(py2, cy2); }
};
}

double forward(Workspace& ws, int lx, int ly, int stride, const GapModel& g, const float* loop_x, const float* loop_y) {
    if (ws.fwd.size() < (size_t)(lx + 1) * stride) ws.fwd.resize((size_t)(lx + 1) * stride);
    Lines L(ws, ly, stride, g, loop_y);
    const Ramp r1(L.e1), r2(L.e2);
    ws.shift.assign(lx + 2, 0);
    int shift = 0, total_shift = 0;
    double total = 0;                                       // partition function, scaled by 2^-total_shift
    for (int i = 1; i <= lx; i++) {
        const float* e = ws.emit.data() + (size_t)(i - 1) * stride - 1;      // e[j], j from 1
        const double s0 = L.tail_x(i - 1) * std::ldexp(1.0, -std::min(shift, 1000));
        const V8 sv = all((float)(i == 1 ? s0 : s0 * L.both));
        const float ax_prev = i > 1 ? loop_x[i - 2] : 1.f, ax = loop_x[i - 1];
        const V8 cx = all(ax_prev), oxv1 = all(L.o1 * ax), oxv2 = all(L.o2 * ax), ev1 = all(L.e1), ev2 = all(L.e2);
        const V8 vo1 = all(L.o1), vo2 = all(L.o2), vc1 = all(L.c1), vc2 = all(L.c2);
        V8 top = all(0.f);
        for (int j = 1; j <= ly; j += 8) {
            V8 in = ld(L.pm + j - 1) + cx * (ld(L.px1 + j - 1) + ld(L.px2 + j - 1))
                  + ld(L.insy + j - 1) * (ld(L.py1 + j - 1) + ld(L.py2 + j - 1)) + sv * ld(L.lead + j - 1);
            V8 m = ld(e + j) * in;
            st(L.cm + j, m);
            V8 mp = ld(L.pm + j);
            V8 x1 = oxv1 * mp + ev1 * ld(L.px1 + j), x2 = oxv2 * mp + ev2 * ld(L.px2 + j);
            st(L.cx1 + j, x1);
            st(L.cx2 + j, x2);
            top = m > top ? m : top; top = x2 > top ? x2 : top;
        }
        // column 1 with row > 1: only one chain overhangs when j-1 == 0
        if (i > 1) {
            float in = L.pm[0] + (float)s0;
            L.cm[1] = e[1] * in;
        }
        for (int j = ly + 1; j < stride + 8; j++) L.cm[j] = L.cx1[j] = L.cx2[j] = 0;
        L.cm[0] = L.cx1[0] = L.cx2[0] = 0;
        L.cy1[0] = L.cy2[0] = 0;
        V8 k1 = all(0.f), k2 = all(0.f);
        for (int j = 1; j <= ly; j += 8) {                  // v[j] = u[j] + e*v[j-1]
            const V8 m = ld(L.insy + j) * ld(L.cm + j - 1);
            const V8 y1 = r1.right(vo1 * m + vc1 * ld(L.cx1 + j - 1)) + r1.up * k1;
            const V8 y2 = r2.right(vo2 * m + vc2 * ld(L.cx2 + j - 1)) + r2.up * k2;
            st(L.cy1 + j, y1); st(L.cy2 + j, y2);
            k1 = last_lane(y1); k2 = last_lane(y2);
        }
        for (int j = ly + 1; j < stride + 8; j++) L.cy1[j] = L.cy2[j] = 0;
        float t = 0;
        for (int k = 0; k < 8; k++) t = std::max(t, top[k]);
        float* arr[5] = {L.cm, L.cx1, L.cx2, L.cy1, L.cy2};
        rescale(arr, 5, stride, t, shift);
        ws.shift[i] = shift;
        std::memcpy(ws.fwd.data() + (size_t)i * stride, L.cm, sizeof(float) * stride);
        // close paths ending here
        V8 acc = all(0.f);
        for (int j = 1; j <= ly; j += 8) acc += ld(L.cm + j) * ld(L.trail + j);
        double open_end = 0;
        for (int k = 0; k < 8; k++) open_end += acc[k];
        open_end -= L.cm[ly];                                 // L.trail[ly] == 1, handled separately
        double part = L.tail_x(lx - i) * ((i < lx ? L.both : 1.f) * std::max(open_end, 0.0) + L.cm[ly]);
        int d = shift - total_shift;
        if (d > 0) { total = std::ldexp(total, -std::min(d, 1000)) + part; total_shift = shift; }
        else total += std::ldexp(part, std::max(d, -1000));
        L.advance();
    }
    ws.total = total;
    ws.total_shift = total_shift;
    return total > 0 ? std::log(total) + total_shift * 0.6931471805599453 : -1e30;
}

double backward(Workspace& ws, int lx, int ly, int stride, const GapModel& g, const float* loop_x, const float* loop_y, float share) {
    if (!(ws.total > 0)) return -1e30;
    double total = 0; int total_shift = 0;                  // the same sum gathered from the start side
    Lines L(ws, ly, stride, g, loop_y);
    const Ramp r1(L.e1), r2(L.e2);
    int shift = 0;
    for (int i = lx; i >= 1; i--) {
        // L.pm.. hold row i+1 (backward values), L.em = emission(i+1,j+1)*M(i+1,j+1)
        if (i < lx) {
            const float* e = ws.emit.data() + (size_t)i * stride;             // e[j] = emission(i+1, j+1)
            for (int j = 0; j < ly; j += 8) st(L.em + j, ld(e + j) * ld(L.pm + j + 1));
            for (int j = ly; j < stride + 8; j++) L.em[j] = 0;
        } else std::fill(L.em, L.em + stride + 8, 0.f);
        const double s0 = L.tail_x(lx - i) * std::ldexp(1.0, -std::min(shift, 1000));
        const V8 sv = all((float)(i == lx ? s0 : s0 * L.both));
        const float ax = loop_x[i - 1], ax_next = i < lx ? loop_x[i] : 1.f;
        const V8 vax = all(ax), oxn1 = all(L.o1 * ax_next), oxn2 = all(L.o2 * ax_next), ev1 = all(L.e1), ev2 = all(L.e2);
        const V8 vo1 = all(L.o1), vo2 = all(L.o2), vc1 = all(L.c1), vc2 = all(L.c2);
        V8 k1 = all(0.f), k2 = all(0.f);
        for (int j = ly / 8 * 8; j >= 0; j -= 8) {          // v[j] = u[j] + e*v[j+1], u is zero beyond ly
            const V8 u = ld(L.insy + j) * ld(L.em + j);
            const V8 y1 = r1.left(u) + r1.down * k1, y2 = r2.left(u) + r2.down * k2;
            st(L.cy1 + j, y1); st(L.cy2 + j, y2);
            k1 = first_lane(y1); k2 = first_lane(y2);
        }
        for (int j = ly + 1; j < stride + 8; j++) L.cy1[j] = L.cy2[j] = 0;
        V8 top = all(0.f);
        for (int j = 0; j <= ly; j += 8) {
            V8 en = ld(L.em + j), y1 = ld(L.cy1 + j + 1), y2 = ld(L.cy2 + j + 1), iy = ld(L.insy_next + j);
            V8 x1n = ld(L.px1 + j), x2n = ld(L.px2 + j);
            st(L.cx1 + j, vax * en + ev1 * x1n + vc1 * y1);
            st(L.cx2 + j, vax * en + ev2 * x2n + vc2 * y2);
            V8 m = en + oxn1 * x1n + oxn2 * x2n + iy * (vo1 * y1 + vo2 * y2) + sv * ld(L.trail + j);
            st(L.cm + j, m);
            top = m > top ? m : top;
        }
        if (i < lx) L.cm[ly] = (float)(L.o1 * ax_next * L.px1[ly] + L.o2 * ax_next * L.px2[ly] + s0);
        for (int j = ly + 1; j < stride + 8; j++) L.cm[j] = L.cx1[j] = L.cx2[j] = 0;
        float t = 0;
        for (int k = 0; k < 8; k++) t = std::max(t, top[k]);
        float* arr[5] = {L.cm, L.cx1, L.cx2, L.cy1, L.cy2};
        rescale(arr, 5, stride, t, shift);
        {
            const float* e = ws.emit.data() + (size_t)(i - 1) * stride - 1;
            V8 acc = all(0.f);
            for (int j = 1; j <= ly; j += 8) acc += ld(L.lead + j - 1) * (ld(e + j) * ld(L.cm + j));
            double open_start = 0;
            for (int k = 0; k < 8; k++) open_start += acc[k];
            const double flush = (double)e[1] * L.cm[1];        // lead[0] == 1: x alone overhangs
            const double part = L.tail_x(i - 1) * ((i > 1 ? L.both : 1.f) * std::max(open_start - flush, 0.0) + flush);
            const int d = shift - total_shift;
            if (d > 0) { total = std::ldexp(total, -std::min(d, 1000)) + part; total_shift = shift; }
            else total += std::ldexp(part, std::max(d, -1000));
        }
        const float* f = ws.fwd.data() + (size_t)i * stride;
        float* out = ws.post.data() + (size_t)(i - 1) * stride - 1;
        const double k = std::ldexp(1.0 / ws.total, std::max(-240, std::min(240, ws.shift[i] + shift - ws.total_shift)));
        const double half_k = std::sqrt(k);
        const V8 ka = all((float)half_k), kb = all((float)half_k * share);
        for (int j = 1; j <= ly; j += 8) st(out + j, ld(out + j) + (ld(f + j) * ka) * (ld(L.cm + j) * kb));
        L.advance();
    }
    return total > 0 ? std::log(total) + total_shift * 0.6931471805599453 : -1e30;
}

void careful(Workspace& ws, int lx, int ly, int stride, const GapModel& g, const float* loop_x, const float* loop_y, float share) {
    // Arrays are (row, column) of residues consumed; rows are normalised by their
    // maximum, whose logs accumulate in `at`.
    typedef std::vector<double> Row;
    const int w = ly + 2;
    const double o1 = std::exp((double)g.open1), e1 = std::exp((double)g.ext1), o2 = std::exp((double)g.open2), e2 = std::exp((double)g.ext2);
    const double c1 = std::exp((double)g.cross1), c2 = std::exp((double)g.cross2);
    auto hang = [&](int a, int b) {
        double v = 0;
        if (a) v += g.tail_open + (double)g.tail_ext * a;
        if (b) v += g.tail_open + (double)g.tail_ext * b;
        return v + (a && b ? (double)g.both : 0.0);
    };
    auto emit = [&](int i, int j) { return i <= lx && j <= ly ? (double)ws.emit[(size_t)(i - 1) * stride + j - 1] : 0.0; };
    auto fx = [&](int i) { return i >= 1 && i <= lx ? (double)loop_x[i - 1] : 1.0; };
    auto fy = [&](int j) { return j >= 1 && j <= ly ? (double)loop_y[j - 1] : 1.0; };
    Row m(w), a1(w), a2(w), b1(w), b2(w), pm(w), p1(w), p2(w), q1(w), q2(w);
    std::vector<double> store((size_t)(lx + 1) * w), at(lx + 2, 0.0);
    double level = 0, z = -1e300;
    auto add_log = [](double u, double v) { return u > v ? u + std::log1p(std::exp(v - u)) : v + std::log1p(std::exp(u - v)); };
    auto normalise = [&]() {
        double top = 0;
        for (int j = 0; j < w; j++) top = std::max({top, m[j], a1[j], a2[j], b1[j], b2[j]});
        if (top <= 0) return;
        for (int j = 0; j < w; j++) { m[j] /= top; a1[j] /= top; a2[j] /= top; b1[j] /= top; b2[j] /= top; }
        level += std::log(top);
    };
    for (int i = 1; i <= lx; i++) {
        m[0] = a1[0] = a2[0] = b1[0] = b2[0] = 0;
        for (int j = 1; j <= ly; j++) {
            m[j] = emit(i, j) * (pm[j - 1] + fx(i - 1) * (p1[j - 1] + p2[j - 1]) + fy(j - 1) * (q1[j - 1] + q2[j - 1]) + std::exp(hang(i - 1, j - 1) - level));
            a1[j] = o1 * fx(i) * pm[j] + e1 * p1[j];
            a2[j] = o2 * fx(i) * pm[j] + e2 * p2[j];
            b1[j] = o1 * fy(j) * m[j - 1] + e1 * b1[j - 1] + c1 * a1[j - 1];
            b2[j] = o2 * fy(j) * m[j - 1] + e2 * b2[j - 1] + c2 * a2[j - 1];
        }
        normalise();
        at[i] = level;
        std::copy(m.begin(), m.end(), store.begin() + (size_t)i * w);
        for (int j = 1; j <= ly; j++) if (m[j] > 0) z = add_log(z, std::log(m[j]) + level + hang(lx - i, ly - j));
        pm.swap(m); p1.swap(a1); p2.swap(a2); q1.swap(b1); q2.swap(b2);
    }
    for (Row* r : {&m, &a1, &a2, &b1, &b2, &pm, &p1, &p2, &q1, &q2}) std::fill(r->begin(), r->end(), 0.0);
    level = 0;
    for (int i = lx; i >= 1; i--) {
        for (int j = ly; j >= 1; j--) {
            const double n = i < lx && j < ly ? emit(i + 1, j + 1) * pm[j + 1] : 0.0;
            b1[j] = fy(j) * n + e1 * b1[j + 1];
            b2[j] = fy(j) * n + e2 * b2[j + 1];
            a1[j] = fx(i) * n + e1 * p1[j] + c1 * b1[j + 1];
            a2[j] = fx(i) * n + e2 * p2[j] + c2 * b2[j + 1];
            m[j] = n + fx(i + 1) * (o1 * p1[j] + o2 * p2[j]) + fy(j + 1) * (o1 * b1[j + 1] + o2 * b2[j + 1]) + std::exp(hang(lx - i, ly - j) - level);
        }
        m[ly + 1] = a1[ly + 1] = a2[ly + 1] = b1[ly + 1] = b2[ly + 1] = 0;
        normalise();
        const double* f = store.data() + (size_t)i * w;
        float* out = ws.post.data() + (size_t)(i - 1) * stride - 1;
        for (int j = 1; j <= ly; j++) if (f[j] > 0 && m[j] > 0) out[j] += (float)(share * std::exp(std::log(f[j]) + std::log(m[j]) + at[i] + level - z));
        pm.swap(m); p1.swap(a1); p2.swap(a2); q1.swap(b1); q2.swap(b2);
    }
}

// raw (log scale) -> emit (odds), adding support from neighbours on the same diagonal
void set_emission(Workspace& ws, int lx, int ly, int stride, double temper, double bias, double context, int width) {
    const float* raw = ws.raw.data();
    std::vector<float> acc(stride + 8);
    double norm = 0;
    std::vector<float> kern(width + 1, 0.f);
    for (int d = 1; d <= width; d++) norm += 2 * (kern[d] = (float)(width + 1 - d));
    for (int d = 1; d <= width; d++) kern[d] = (float)(kern[d] / norm * context * temper);
    const V8 vt = all((float)temper), vb = all((float)bias);
    const bool smooth = context != 0 && width > 0;
    for (int i = 0; i < lx; i++) {
        const float* r = raw + (size_t)i * stride;
        for (int j = 0; j < ly; j += 8) st(acc.data() + j, vt * ld(r + j) + vb);
        if (smooth) for (int d = 1; d <= width; d++) {
            const V8 w = all(kern[d]);
            if (i >= d) {
                const float* up = r - (size_t)d * stride;                  // pairs (i-d, j-d)
                for (int j = d; j < ly; j += 8) st(acc.data() + j, ld(acc.data() + j) + w * ld(up + j - d));
            }
            if (i + d < lx) {
                const float* dn = r + (size_t)d * stride + d;              // pairs (i+d, j+d)
                int j = 0;
                for (; j + 8 <= ly - d; j += 8) st(acc.data() + j, ld(acc.data() + j) + w * ld(dn + j));
                for (; j < ly - d; j++) acc[j] += kern[d] * dn[j];
            }
        }
        float* o = ws.emit.data() + (size_t)i * stride;
        for (int j = 0; j < stride; j += 8) st(o + j, vexp(ld(acc.data() + j)));
    }
}

static void reserve(Workspace& ws, int lx, int stride) {
    size_t n = (size_t)lx * stride + 16;
    if (ws.emit.size() < n) ws.emit.resize(n);
    if (ws.raw.size() < n) ws.raw.resize(n);
}

void raw_from_residues(Workspace& ws, const Sequence& x, const Sequence& y, int stride, const float score[21][21]) {
    const int lx = x.size(), ly = y.size();
    reserve(ws, lx, stride);
    std::vector<float> table((size_t)21 * stride, 0.f);
    for (int a = 0; a < 21; a++) for (int j = 0; j < ly; j++) table[(size_t)a * stride + j] = score[a][y.code[j]];
    for (int i = 0; i < lx; i++)
        std::memcpy(ws.raw.data() + (size_t)i * stride, table.data() + (size_t)x.code[i] * stride, sizeof(float) * stride);
}

// ws.xprof: lx rows of 20; ws.yprof: 20 rows of stride (column-major by residue)
void raw_from_profiles(Workspace& ws, int lx, int ly, int stride) {
    reserve(ws, lx, stride);
    const float* py = ws.yprof.data();
    for (int i = 0; i < lx; i++) {
        const float* px = ws.xprof.data() + (size_t)i * 20;
        float* r = ws.raw.data() + (size_t)i * stride;
        for (int j = 0; j < stride; j += 8) {
            V8 s = all(1e-4f);
            for (int a = 0; a < 20; a++) s += all(px[a]) * ld(py + (size_t)a * stride + j);
            s = s > all(1e-4f) ? s : all(1e-4f);
            st(r + j, vlog(s));
        }
    }
}

SparseMap harvest(const Workspace& ws, int lx, int ly, int stride, float cutoff) {
    SparseMap m;
    m.start.resize(lx + 1);
    m.start[0] = 0;
    m.col.reserve((size_t)lx * 4);
    m.val.reserve((size_t)lx * 4);
    const V8 cut = all(cutoff);
    for (int i = 0; i < lx; i++) {
        const float* p = ws.post.data() + (size_t)i * stride;
        for (int j = 0; j < ly; j += 8) {
            I8 hit = ld(p + j) >= cut;
            int any = 0;
            for (int k = 0; k < 8; k++) any |= hit[k];
            if (!any) continue;
            for (int k = j; k < std::min(j + 8, ly); k++)
                if (p[k] >= cutoff) { m.col.push_back(k); m.val.push_back(std::min(p[k], 1.f)); }
        }
        m.start[i + 1] = (uint32_t)m.col.size();
    }
    return m;
}
