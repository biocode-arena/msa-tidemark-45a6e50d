// Tidemark - tree, transitive support, progressive assembly and refinement.
#include "assemble.h"
#include <algorithm>
#include <cmath>
#include <iterator>
#include <numeric>

std::vector<double> similarity(const PairMaps& pm, const std::vector<int>& len) {
    const int n = pm.n;
    std::vector<double> s((size_t)n * n, 1.0);
    for (int x = 0; x < n; x++) for (int y = x + 1; y < n; y++) {
        double sum = 0;
        for (float v : pm.at(x, y).val) sum += v;
        s[(size_t)x * n + y] = s[(size_t)y * n + x] = std::min(1.0, sum / std::max(1, std::min(len[x], len[y])));
    }
    return s;
}

// Average linkage on similarities; ties resolve to the lowest indices.
Tree build_tree(const std::vector<double>& sim, int n) {
    Tree t; t.n = n;
    std::vector<double> d(sim);
    std::vector<int> node(n), size(n, 1), best(n, -1);
    std::vector<char> live(n, 1);
    std::iota(node.begin(), node.end(), 0);
    auto rescan = [&](int i) {
        best[i] = -1;
        for (int j = 0; j < n; j++) if (j != i && live[j] && (best[i] < 0 || d[(size_t)i * n + j] > d[(size_t)i * n + best[i]])) best[i] = j;
    };
    for (int i = 0; i < n; i++) rescan(i);
    for (int k = 0; k + 1 < n; k++) {
        int a = -1;
        for (int i = 0; i < n; i++) if (live[i] && best[i] >= 0 && (a < 0 || d[(size_t)i * n + best[i]] > d[(size_t)a * n + best[a]])) a = i;
        int b = best[a];
        if (a > b) std::swap(a, b);
        t.joins.push_back({node[a], node[b], 1.0 - d[(size_t)a * n + b]});
        live[b] = 0;
        for (int j = 0; j < n; j++) if (live[j] && j != a) {
            double v = (d[(size_t)a * n + j] * size[a] + d[(size_t)b * n + j] * size[b]) / (size[a] + size[b]);
            d[(size_t)a * n + j] = d[(size_t)j * n + a] = v;
        }
        size[a] += size[b];
        node[a] = n + k;
        rescan(a);
        for (int j = 0; j < n; j++) if (live[j] && j != a) {
            if (best[j] == a || best[j] == b) rescan(j);
            else if (d[(size_t)j * n + a] > d[(size_t)j * n + best[j]]) best[j] = a;
        }
    }
    return t;
}

static std::vector<std::vector<int>> leaves_below(const Tree& t) {
    std::vector<std::vector<int>> m(t.n + t.joins.size());
    for (int i = 0; i < t.n; i++) m[i] = {i};
    for (size_t k = 0; k < t.joins.size(); k++) {
        auto& v = m[t.n + k];
        v = m[t.joins[k].left];
        v.insert(v.end(), m[t.joins[k].right].begin(), m[t.joins[k].right].end());
        std::sort(v.begin(), v.end());
    }
    return m;
}

std::vector<int> meeting_joins(const Tree& t) {
    std::vector<int> m((size_t)t.n * t.n, -1);
    auto below = leaves_below(t);
    for (size_t k = 0; k < t.joins.size(); k++) for (int a : below[t.joins[k].left]) for (int b : below[t.joins[k].right])
        m[(size_t)a * t.n + b] = m[(size_t)b * t.n + a] = (int)k;
    return m;
}

// Each branch length is shared by the leaves below it, so close relatives split
// the influence that a lone sequence keeps for itself.
std::vector<double> leaf_weights(const Tree& t, double power) {
    std::vector<double> w(t.n, 1.0);
    if (t.n < 3) return w;
    auto below = leaves_below(t);
    std::vector<double> h(below.size(), 0.0);
    for (size_t k = 0; k < t.joins.size(); k++) h[t.n + k] = std::max({t.joins[k].height, h[t.joins[k].left], h[t.joins[k].right]});
    std::fill(w.begin(), w.end(), 0.02);
    for (size_t k = 0; k < t.joins.size(); k++) for (int c : {t.joins[k].left, t.joins[k].right})
        for (int leaf : below[c]) w[leaf] += (h[t.n + k] - h[c]) / below[c].size();
    double s = 0;
    for (double& v : w) { v = std::pow(v, power); s += v; }
    for (double& v : w) v *= t.n / s;
    return w;
}

void relax(PairMaps& pm, const std::vector<int>& len, const std::vector<double>& weight,
           const std::vector<double>& sim, const Options& o, int threads) {
    const int n = pm.n;
    if (n < 3) return;
    std::vector<std::pair<int, int>> jobs;
    for (int x = 0; x < n; x++) for (int y = x + 1; y < n; y++) jobs.push_back({x, y});
    PairMaps next; next.init(n);
    std::vector<std::vector<float>> scratch(std::max(1, threads));
    parallel_for((int)jobs.size(), threads, [&](int job, int worker) {
        const int x = jobs[job].first, y = jobs[job].second, lx = len[x], ly = len[y];
        std::vector<int> via;
        for (int z = 0; z < n; z++) if (z != x && z != y) via.push_back(z);
        if ((int)via.size() > o.relax_max) {
            auto key = [&](int z) { return weight[z] * sim[(size_t)x * n + z] * sim[(size_t)z * n + y]; };
            std::sort(via.begin(), via.end(), [&](int a, int b) { double u = key(a), v = key(b); return u != v ? u > v : a < b; });
            via.resize(o.relax_max);
            std::sort(via.begin(), via.end());
        }
        double tot = weight[x] + weight[y];
        for (int z : via) tot += weight[z];
        const SparseMap& base = pm.at(x, y);
        SparseMap& out = next.at(x, y);
        out.start.assign(lx + 1, 0);
        auto& row = scratch[worker];
        if ((int)row.size() < ly) row.resize(ly);
        const float self = (float)((weight[x] + weight[y]) / tot);
        const float cut = (float)o.cutoff;
        for (int i = 0; i < lx; i++) {
            int lo = ly, hi = -1;                        // touched part of the row; columns are sorted
            auto touch = [&](const SparseMap& m, uint32_t r) {
                if (m.start[r] == m.start[r + 1]) return;
                const int a = (int)m.col[m.start[r]], b = (int)m.col[m.start[r + 1] - 1];
                if (hi < 0) { lo = a; hi = b; std::fill(row.begin() + a, row.begin() + b + 1, 0.f); return; }
                if (a < lo) { std::fill(row.begin() + a, row.begin() + lo, 0.f); lo = a; }
                if (b > hi) { std::fill(row.begin() + hi + 1, row.begin() + b + 1, 0.f); hi = b; }
            };
            touch(base, i);
            for (uint32_t k = base.start[i]; k < base.start[i + 1]; k++) row[base.col[k]] += self * base.val[k];
            for (int z : via) {
                const SparseMap &a = pm.at(x, z), &b = pm.at(z, y);
                const float wz = (float)(weight[z] / tot);
                for (uint32_t k = a.start[i]; k < a.start[i + 1]; k++) {
                    const float v = wz * a.val[k];
                    const uint32_t r = a.col[k];
                    touch(b, r);
                    for (uint32_t q = b.start[r]; q < b.start[r + 1]; q++) row[b.col[q]] += v * b.val[q];
                }
            }
            for (int j = lo; j <= hi; j++) if (row[j] >= cut) { out.col.push_back(j); out.val.push_back(row[j]); }
            out.start[i + 1] = (uint32_t)out.col.size();
        }
        next.at(y, x) = transpose(out, ly);
    });
    pm.m.swap(next.m);
}

namespace {
struct Block { std::vector<int> member; int width = 0; };

class Assembler {
public:
    Assembler(const PairMaps& pm, const std::vector<int>& len, const std::vector<double>& w, int threads)
        : pm_(pm), len_(len), w_(w), threads_(threads), col_(len.size()) {
        for (size_t s = 0; s < len.size(); s++) { col_[s].resize(len[s]); std::iota(col_[s].begin(), col_[s].end(), 0); }
    }
    // Align two blocks by the path of greatest weighted support; returns its score.
    // The recursion overwrites the support matrix with best prefix scores.
    double join(const Block& a, const Block& b, Block& out) {
        support(a, b);
        return trace(a, b, out);
    }
    // Same for two halves of one alignment, taken only if it beats the present one.
    // where_a/where_b give each old column's index in the squeezed halves, or -1.
    bool improve(const Block& a, const Block& b, const std::vector<int>& where_a, const std::vector<int>& where_b, Block& out) {
        support(a, b);
        double now = 0;
        for (size_t c = 0; c < where_a.size(); c++) if (where_a[c] >= 0 && where_b[c] >= 0) now += cell(where_a[c] + 1)[where_b[c]];
        const double best = solve(a.width, b.width);
        if (!(best > now * (1 + 1e-5) + 1e-9)) return false;
        walk(a, b, out);
        return true;
    }
    // Drops columns the block leaves empty; returns old column -> new column or -1.
    std::vector<int> squeeze(Block& b) {
        std::vector<int> used(b.width, 0);
        for (int s : b.member) for (int v : col_[s]) used[v] = 1;
        int c = 0;
        for (int& u : used) u = u ? c++ : -1;
        for (int s : b.member) for (int& v : col_[s]) v = used[v];
        b.width = c;
        return used;
    }
    std::vector<std::vector<int>>& columns() { return col_; }
private:
    float* cell(int row) { return grid_.data() + (size_t)row * stride_ + 8; }   // [-1] is the empty prefix
    double trace(const Block& a, const Block& b, Block& out) {
        const double best = solve(a.width, b.width);
        walk(a, b, out);
        return best;
    }
    double solve(int la, int lb) {
        for (int i = 1; i <= la; i++) {
            const float* up = cell(i - 1);
            float* now = cell(i);
            now[-1] = 0;
            #pragma GCC ivdep
            for (int j = 0; j < lb; j++) { const float d = up[j - 1] + now[j]; now[j] = d > up[j] ? d : up[j]; }
            float run = 0;                                   // best so far along the row
            int j = 0;
            for (; j + 8 <= lb; j += 8) {                    // skip blocks that already ascend
                int bad = now[j] < run;
                for (int k = 1; k < 8; k++) { bad |= now[j + k] < now[j + k - 1]; }
                if (bad) for (int k = 0; k < 8; k++) { if (now[j + k] < run) now[j + k] = run; else run = now[j + k]; }
                else run = now[j + 7];
            }
            for (; j < lb; j++) { if (now[j] < run) now[j] = run; else run = now[j]; }
        }
        return la && lb ? cell(la)[lb - 1] : 0.0;
    }
    void walk(const Block& a, const Block& b, Block& out) {
        std::vector<int> ca(a.width), cb(b.width);
        std::vector<uint8_t> path;                           // 0 pair, 1 column of a alone, 2 column of b alone
        for (int i = a.width, j = b.width; i > 0 || j > 0;) {
            uint8_t k;
            if (i == 0) k = 2;
            else if (j == 0) k = 1;
            else {
                const float v = cell(i)[j - 1];
                k = v == cell(i - 1)[j - 1] ? 1 : v == cell(i)[j - 2] ? 2 : 0;
            }
            path.push_back(k);
            if (k != 2) i--;
            if (k != 1) j--;
        }
        int i = 0, j = 0, c = 0;
        for (size_t p = path.size(); p-- > 0; c++) {
            if (path[p] != 2) ca[i++] = c;
            if (path[p] != 1) cb[j++] = c;
        }
        for (int s : a.member) for (int& v : col_[s]) v = ca[v];
        for (int s : b.member) for (int& v : col_[s]) v = cb[v];
        out.member.clear();
        std::merge(a.member.begin(), a.member.end(), b.member.begin(), b.member.end(), std::back_inserter(out.member));
        out.width = c;
    }
    void support(const Block& a, const Block& b) {
        const int la = a.width, lb = b.width;
        stride_ = (size_t)lb + 16;
        grid_.assign((size_t)(la + 1) * stride_, 0.f);
        double wa = 0, wb = 0;
        for (int s : a.member) wa += w_[s];
        for (int s : b.member) wb += w_[s];
        const double norm = wa * wb;
        const int parts = threads_ > 1 && (double)a.member.size() * b.member.size() * la > 1e5 ? threads_ * 2 : 1;
        parallel_for(parts, threads_, [&](int p, int) {       // disjoint column ranges of a
            const int lo = (int)((int64_t)la * p / parts), hi = (int)((int64_t)la * (p + 1) / parts);
            for (int x : a.member) {
                const auto& cx = col_[x];
                const int i0 = (int)(std::lower_bound(cx.begin(), cx.end(), lo) - cx.begin());
                for (int y : b.member) {
                    const SparseMap& m = pm_.at(x, y);
                    const int* cy = col_[y].data();
                    const float w = (float)(w_[x] * w_[y] / norm);
                    for (int i = i0; i < len_[x] && cx[i] < hi; i++) {
                        float* row = cell(cx[i] + 1);
                        for (uint32_t q = m.start[i]; q < m.start[i + 1]; q++) row[cy[m.col[q]]] += w * m.val[q];
                    }
                }
            }
        });
    }
    const PairMaps& pm_;
    const std::vector<int>& len_;
    const std::vector<double>& w_;
    int threads_;
    std::vector<std::vector<int>> col_;
    std::vector<float> grid_;
    size_t stride_ = 0;
};
}

std::vector<std::vector<int>> assemble(const PairMaps& pm, const std::vector<int>& len, const Tree& t,
                                       const std::vector<double>& weight, const Options& o, int threads, int& width) {
    const int n = t.n;
    Assembler as(pm, len, weight, threads);
    std::vector<Block> node(n + t.joins.size());
    for (int i = 0; i < n; i++) { node[i].member = {i}; node[i].width = len[i]; }
    for (size_t k = 0; k < t.joins.size(); k++) as.join(node[t.joins[k].left], node[t.joins[k].right], node[n + k]);
    Block whole = node.back();
    if (n > 2) {
        // Re-align each side of every tree edge until nothing improves.
        auto below = leaves_below(t);
        std::vector<int> all(n);
        std::iota(all.begin(), all.end(), 0);
        for (int round = 0; round < o.refine; round++) {
            bool changed = false;
            for (int e = 0; e + 1 < (int)below.size(); e++) {
                if (n + (int)t.joins.size() - 1 == e) continue;
                Block a, b;
                a.member = below[e];
                if (e >= n && (int)a.member.size() == n) continue;
                std::set_difference(all.begin(), all.end(), a.member.begin(), a.member.end(), std::back_inserter(b.member));
                a.width = b.width = whole.width;
                auto saved = as.columns();
                const auto wa = as.squeeze(a), wb = as.squeeze(b);
                Block merged;
                if (as.improve(a, b, wa, wb, merged)) { whole = merged; changed = true; }
                else as.columns().swap(saved);
            }
            if (!changed) break;
        }
    }
    width = whole.width;
    return as.columns();
}
