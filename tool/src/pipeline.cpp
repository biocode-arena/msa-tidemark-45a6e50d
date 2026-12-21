// Tidemark - residue model -> pair posteriors -> profile round -> transitive
// support -> assembly.
#include "pipeline.h"
#include "pair_hmm.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

static void flush_denormals() {
#if defined(__SSE__)
    _mm_setcsr(_mm_getcsr() | 0x8040);
#endif
}

// One member of the parameter ensemble.
struct Variant { GapModel gap; double temper, bias, context; };

// Members sit at the centre and on a fixed low-discrepancy cloud around it, so
// the averaged posterior does not hinge on any single setting.
static std::vector<Variant> make_ensemble(const Options& o, bool profile) {
    std::vector<Variant> v;
    const int k = std::max(1, o.members);
    for (int m = 0; m < k; m++) {
        auto wobble = [&](int axis) {               // -1..1, zero for the first member
            static const double step[8] = {.8191725134, .6710436067, .5497004779, .4503008203, .3688750, .3021713, .2475287, .2027649};
            double u = .5 + m * step[axis];
            return (2 * (u - std::floor(u)) - 1) * o.spread;
        };
        const bool local = m < o.local_mix * k;
        Variant q;
        q.temper = (profile ? o.prof_temper : o.temper) * (1 + .15 * wobble(0));
        q.bias = (profile ? o.prof_bias : o.bias) + .05 * wobble(1);
        q.context = std::max(0.0, o.context + .15 * wobble(2));
        GapModel& g = q.gap;
        g.open1 = (float)(o.open1 + .7 * wobble(3));
        g.ext1 = (float)(o.ext1 * (1 + .3 * wobble(4)));
        g.open2 = (float)(o.open2 + .7 * wobble(5));
        g.ext2 = (float)(o.ext2 * std::exp(.5 * wobble(6)));
        g.cross1 = g.cross2 = (float)(o.cross + .7 * wobble(7));
        g.tail_open = (float)(local ? o.local_open : o.tail_open);
        g.tail_ext = local ? 0.f : (float)o.tail_ext;
        g.both = local ? 0.f : (float)o.both_tails;
        v.push_back(q);
    }
    return v;
}

// exp(half of the loop term) for every residue, smoothed over a short window
static std::vector<float> loop_factor(const Sequence& s, const ResidueModel& rm, double strength) {
    const int n = s.size();
    std::vector<float> f(n, 1.f);
    if (strength == 0) return f;
    for (int i = 0; i < n; i++) {
        double a = 0, w = 0;
        for (int d = -3; d <= 3; d++) if (i + d >= 0 && i + d < n) { double k = 4 - std::abs(d); a += k * rm.gappy[s.code[i + d]]; w += k; }
        f[i] = (float)std::exp(.5 * strength * a / w);
    }
    return f;
}

namespace {
class Pipeline {
public:
    Pipeline(const std::vector<Sequence>& s, ResidueModel& rm, const Options& o, int threads, const MapObserver& watch)
        : watch_(watch), seq_(s), rm_(rm), o_(o), threads_(threads), n_((int)s.size()), ws_(std::max(1, threads)) {
        for (auto& q : s) len_.push_back(q.size());
        for (int x = 0; x < n_; x++) for (int y = x + 1; y < n_; y++) jobs_.push_back({x, y});
        // longest work first keeps the threads busy to the end
        std::stable_sort(jobs_.begin(), jobs_.end(), [&](auto& a, auto& b) {
            return (int64_t)len_[a.first] * len_[a.second] > (int64_t)len_[b.first] * len_[b.second]; });
        int64_t big = 0;
        double cells = 0;
        for (auto& j : jobs_) cells += (double)len_[j.first] * len_[j.second];
        if (cells > o.economy) o_.members = std::min(o_.members, 2);          // very large inputs: thinner ensemble
        if (cells > 4 * o.economy) { o_.members = 1; o_.cutoff = std::max(o_.cutoff, 0.02); }
        for (auto& j : jobs_) big = std::max(big, (int64_t)(len_[j.first] + 1) * (len_[j.second] + 16));
        dp_threads_ = (int)std::max<int64_t>(1, std::min<int64_t>(threads, (int64_t)(o.cell_budget / std::max<int64_t>(big, 1))));
        for (auto& q : s) loop_.push_back(loop_factor(q, rm, o.loop));
    }
    std::vector<std::vector<int>> run(int& width) {
        tick("start");
        pairs_from_residues();
        tick("residue posteriors");
        for (int r = 0; r < o_.rounds && n_ > 2; r++) { pairs_from_profiles(); tick("profile posteriors"); }
        if (watch_) watch_(0, maps_);
        auto sim = similarity(maps_, len_);
        Tree tree = build_tree(sim, n_);
        auto w = leaf_weights(tree, o_.weight_pow);
        for (int r = 0; r < o_.relax; r++) relax(maps_, len_, w, sim, o_, threads_);
        if (watch_) watch_(1, maps_);
        tick("transitive support");
        auto c = assemble(maps_, len_, tree, w, o_, threads_, width);
        tick("assembly");
        return c;
    }
private:
    // Averages the posteriors of all members over the scores in ws.raw.
    void score_pair(Workspace& ws, int x, int y, int stride, const float* gx, const float* gy, const std::vector<Variant>& set) const {
        const int lx = len_[x], ly = len_[y];
        const float share = 1.f / set.size();
        ws.post.assign((size_t)lx * stride + 16, 0.f);
        bool safe = !o_.careful;
        for (size_t k = 0; k < set.size() && safe; k++) {
            const Variant& v = set[k];
            set_emission(ws, lx, ly, stride, v.temper, v.bias, v.context, o_.context_w);
            const double a = forward(ws, lx, ly, stride, v.gap, gx, gy);
            const double b = backward(ws, lx, ly, stride, v.gap, gx, gy, share);
            safe = std::fabs(a - b) < 0.002;                // false for NaN as well
        }
        if (safe) return;
        ws.post.assign((size_t)lx * stride + 16, 0.f);
        for (const Variant& v : set) {
            set_emission(ws, lx, ly, stride, v.temper, v.bias, v.context, o_.context_w);
            careful(ws, lx, ly, stride, v.gap, gx, gy, share);
        }
    }
    void pairs_from_residues() {
        maps_.init(n_);
        const auto set = make_ensemble(o_, false);
        float table[21][21];
        rm_.table_at(o_.time, table);
        parallel_for((int)jobs_.size(), dp_threads_, [&](int k, int t) {
            flush_denormals();
            const int x = jobs_[k].first, y = jobs_[k].second, stride = stride_for(len_[y]);
            if (!len_[x] || !len_[y]) { maps_.at(x, y).start.assign(len_[x] + 1, 0); maps_.at(y, x).start.assign(len_[y] + 1, 0); return; }
            Workspace& ws = ws_[t];
            raw_from_residues(ws, seq_[x], seq_[y], stride, table);
            score_pair(ws, x, y, stride, loop_[x].data(), loop_[y].data(), set);
            maps_.at(x, y) = harvest(ws, len_[x], len_[y], stride, (float)o_.cutoff);
            maps_.at(y, x) = transpose(maps_.at(x, y), len_[y]);
        });
    }
    // Every residue gets a column profile: itself plus the residues that other
    // sequences place on it, weighted by posterior.  For the pair (x,y) the
    // evidence y gave to x and x gave to y is withdrawn first, so a pair is only
    // ever judged by third parties and never reinforces its own first guess.
    void pairs_from_profiles() {
        auto sim = similarity(maps_, len_);
        const Tree tree = build_tree(sim, n_);
        const auto meet = meeting_joins(tree);
        auto w = leaf_weights(tree, o_.weight_pow);
        float half[21][20];
        (o_.adapt > 0 ? adapted(w) : rm_).embed_at(o_.prof_time, half);
        std::vector<std::vector<float>> sum(n_), mass(n_);
        auto add = [&](int x, int z, float sign, float* v, float* m) {
            const SparseMap& s = maps_.at(x, z);
            const float wz = sign * (float)(w[z] * o_.prof_weight);
            for (int i = 0; i < len_[x]; i++) for (uint32_t q = s.start[i]; q < s.start[i + 1]; q++) {
                if (s.val[q] < o_.prof_keep) continue;
                const float c = wz * s.val[q];
                v[(size_t)i * 21 + seq_[z].code[s.col[q]]] += c;
                m[i] += c;
            }
        };
        parallel_for(n_, threads_, [&](int x, int) {
            sum[x].assign((size_t)len_[x] * 21, 0.f);
            mass[x].assign(len_[x], (float)o_.prof_self);
            for (int i = 0; i < len_[x]; i++) sum[x][(size_t)i * 21 + seq_[x].code[i]] = (float)o_.prof_self;
            for (int z = 0; z < n_; z++) if (z != x) add(x, z, 1.f, sum[x].data(), mass[x].data());
        });
        // occupancy: how much of the family places a residue opposite each position
        std::vector<std::vector<float>> occ(n_);
        double occ_mass = 0;
        for (int z = 0; z < n_; z++) occ_mass += w[z];
        parallel_for(n_, threads_, [&](int x, int) {
            occ[x].assign(len_[x], 0.f);
            for (int z = 0; z < n_; z++) if (z != x) add_occupancy(x, z, (float)w[z], occ[x]);
        });
        const auto set = make_ensemble(o_, true);
        PairMaps next; next.init(n_);
        parallel_for((int)jobs_.size(), dp_threads_, [&](int k, int t) {
            flush_denormals();
            const int x = jobs_[k].first, y = jobs_[k].second, lx = len_[x], ly = len_[y], stride = stride_for(ly);
            if (!lx || !ly) { next.at(x, y).start.assign(lx + 1, 0); next.at(y, x).start.assign(ly + 1, 0); return; }
            Workspace& ws = ws_[t];
            std::vector<float> mx(mass[x]), my(mass[y]), vx(sum[x]), vy(sum[y]);
            const float far = (float)o_.prof_far - 1;
            const int top = meet[(size_t)x * n_ + y];
            for (int z = 0; z < n_; z++) if (z != x && z != y) {      // a leaf beyond the pair's meeting point, seen from x or y
                if (far != 0 && meet[(size_t)x * n_ + z] >= top) add(x, z, far, vx.data(), mx.data());
                if (far != 0 && meet[(size_t)y * n_ + z] >= top) add(y, z, far, vy.data(), my.data());
            }
            add(x, y, -1.f, vx.data(), mx.data());
            add(y, x, -1.f, vy.data(), my.data());
            ws.xprof.assign((size_t)20 * lx, 0.f);
            ws.yprof.assign((size_t)20 * stride, 0.f);
            const float self = (float)o_.prof_self, cap = (float)o_.prof_cap;
            auto saturate = [&](std::vector<float>& v, std::vector<float>& m, const Sequence& s) {
                for (size_t i = 0; i < m.size(); i++) {           // others' weight o becomes o*cap/(o+cap)
                    const float others = m[i] - self, f = cap / (std::max(others, 0.f) + cap);
                    for (int r = 0; r < 21; r++) v[i * 21 + r] *= f;
                    v[i * 21 + s.code[i]] += self * (1 - f);
                    m[i] = self + others * f;
                }
            };
            if (cap < 1e6f) { saturate(vx, mx, seq_[x]); saturate(vy, my, seq_[y]); }
            auto embed = [&](const float* counts, float m, float* out, int step) {
                for (int r = 0; r < 21; r++) if (counts[r] > 0) for (int a = 0; a < 20; a++) out[(size_t)a * step] += counts[r] / m * half[r][a];
            };
            for (int i = 0; i < lx; i++) embed(&vx[(size_t)i * 21], mx[i], &ws.xprof[(size_t)i * 20], 1);
            for (int j = 0; j < ly; j++) embed(&vy[(size_t)j * 21], my[j], &ws.yprof[j], stride);
            raw_from_profiles(ws, lx, ly, stride);
            auto gx = gap_factor(x, y, occ[x], occ_mass, w), gy = gap_factor(y, x, occ[y], occ_mass, w);
            score_pair(ws, x, y, stride, gx.data(), gy.data(), set);
            next.at(x, y) = harvest(ws, lx, ly, stride, (float)o_.cutoff);
            next.at(y, x) = transpose(next.at(x, y), ly);
        });
        maps_.m.swap(next.m);
    }
    // Residue statistics re-estimated from the confident pairs of this family.
    ResidueModel adapted(const std::vector<double>& w) const {
        double c[20][20] = {};
        for (int x = 0; x < n_; x++) for (int y = x + 1; y < n_; y++) {
            const SparseMap& s = maps_.at(x, y);
            const double k = w[x] * w[y] * 2 / n_;              // n rows give about n-1 independent pairs
            for (int i = 0; i < len_[x]; i++) for (uint32_t q = s.start[i]; q < s.start[i + 1]; q++) {
                const int a = seq_[x].code[i], b = seq_[y].code[s.col[q]];
                if (a < 20 && b < 20 && s.val[q] >= o_.prof_keep) c[a][b] += k * s.val[q];
            }
        }
        // A large set of close relatives must not turn the scores into near identities.
        double sum = 0;
        for (auto& r : c) for (double v : r) sum += v;
        const double f = std::min(1.0, .5 * o_.adapt / std::max(sum, 1e-9));
        for (auto& r : c) for (double& v : r) v *= f;
        return rm_.updated(c, o_.adapt);
    }
    void add_occupancy(int x, int z, float wz, std::vector<float>& v) const {
        const SparseMap& s = maps_.at(x, z);
        for (int i = 0; i < len_[x]; i++) for (uint32_t q = s.start[i]; q < s.start[i + 1]; q++) v[i] += wz * s.val[q];
    }
    // Gaps get cheaper beside residues that third sequences also leave unpaired.
    std::vector<float> gap_factor(int x, int y, const std::vector<float>& occ, double mass, const std::vector<double>& w) const {
        std::vector<float> f(loop_[x]);
        if (o_.prof_gap == 0) return f;
        std::vector<float> v(occ);
        add_occupancy(x, y, -(float)w[y], v);
        const int n = len_[x];
        const double rest = std::max(1e-6, mass - w[x] - w[y]);
        double mean = 0;
        for (float a : v) mean += a / rest / n;
        for (int i = 0; i < n; i++) {
            double a = 0, k = 0;
            for (int d = -2; d <= 2; d++) if (i + d >= 0 && i + d < n) { double c = 3 - std::abs(d); a += c * v[i + d] / rest; k += c; }
            f[i] *= (float)std::exp(.5 * o_.prof_gap * (mean - a / k));
        }
        return f;
    }
    void tick(const char* what) {
        static const bool on = getenv("TIDEMARK_TIMES") != nullptr;
        static auto last = std::chrono::steady_clock::now();
        auto now = std::chrono::steady_clock::now();
        if (on) fprintf(stderr, "%-22s %.3f s\n", what, std::chrono::duration<double>(now - last).count());
        last = now;
    }
    const MapObserver& watch_;
    const std::vector<Sequence>& seq_;
    ResidueModel& rm_;
    Options o_;
    int threads_, n_, dp_threads_ = 1;
    std::vector<int> len_;
    std::vector<std::pair<int, int>> jobs_;
    std::vector<std::vector<float>> loop_;
    std::vector<Workspace> ws_;
    PairMaps maps_;
};
}

std::vector<std::vector<int>> align_family(const std::vector<Sequence>& seqs, ResidueModel& rm, const Options& o,
                                           int threads, int& width, const MapObserver& watch) {
    flush_denormals();
    Pipeline p(seqs, rm, o, threads, watch);
    return p.run(width);
}
