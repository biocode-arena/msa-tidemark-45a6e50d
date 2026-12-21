// Tidemark - residue pair statistics and their powers.
//
// With A(a,b) = q(a,b)/sqrt(p(a)p(b)), odds(a,b) = A(a,b)/sqrt(p(a)p(b)).
// A is symmetric, so A^t (relative divergence t) follows from its spectrum and
// A^(t/2) supplies vectors h(a) with h(a).h(b) = odds_t(a,b).  Averages of such
// vectors over an alignment column therefore stay comparable with the plain
// residue scores.
#include "residue_model.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

static void symmetric_eigen(double a[20][20], double w[20], double v[20][20]) {   // cyclic Jacobi rotations
    const int n = 20;
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) v[i][j] = i == j;
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0;
        for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) off += a[i][j] * a[i][j];
        if (off < 1e-26) break;
        for (int r = 0; r < n; r++) for (int s = r + 1; s < n; s++) {
            if (std::fabs(a[r][s]) < 1e-300) continue;
            double th = (a[s][s] - a[r][r]) / (2 * a[r][s]);
            double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
            double c = 1 / std::sqrt(t * t + 1), d = t * c;
            for (int k = 0; k < n; k++) { double x = a[k][r], y = a[k][s]; a[k][r] = c * x - d * y; a[k][s] = d * x + c * y; }
            for (int k = 0; k < n; k++) { double x = a[r][k], y = a[s][k]; a[r][k] = c * x - d * y; a[s][k] = d * x + c * y; }
            for (int k = 0; k < n; k++) { double x = v[k][r], y = v[k][s]; v[k][r] = c * x - d * y; v[k][s] = d * x + c * y; }
        }
    }
    for (int i = 0; i < n; i++) w[i] = a[i][i];
}

void ResidueModel::load(const std::string& path, double tilt_exponent) {
    tilt = tilt_exponent;
    std::ifstream in(path);
    for (auto& row : q) for (double& x : row) if (!(in >> x)) throw std::runtime_error("bad pair model " + path);
    for (double& x : whole) if (!(in >> x)) throw std::runtime_error("bad pair model " + path);
    refresh();
}

ResidueModel ResidueModel::updated(const double counts[20][20], double prior) const {
    ResidueModel r(*this);
    for (int a = 0; a < 20; a++) for (int b = 0; b < 20; b++) r.q[a][b] = prior * q[a][b] + (counts[a][b] + counts[b][a]) / 2;
    r.refresh();
    return r;
}

void ResidueModel::refresh() {
    double sum = 0;
    for (auto& row : q) for (double x : row) sum += x;
    for (int a = 0; a < 20; a++) { p[a] = 0; for (int b = 0; b < 20; b++) p[a] += (q[a][b] /= sum); }
    double m[20][20];
    for (int a = 0; a < 21; a++) for (int b = 0; b < 21; b++)
        log_odds[a][b] = a < 20 && b < 20 ? (float)std::log(q[a][b] / (p[a] * p[b])) : 0.f;
    for (int a = 0; a < 20; a++) for (int b = 0; b < 20; b++) m[a][b] = (q[a][b] + q[b][a]) / 2 / std::sqrt(p[a] * p[b]);
    symmetric_eigen(m, eig_, vec_);
    // Loop tendency: residues that seldom pair with the hydrophobic group sit on
    // the outside of folds.  Use the mean score against I, L, V, F, M (codes below).
    const int core[5] = {4, 7, 9, 10, 17};
    double mean = 0, var = 0, g[20];
    for (int a = 0; a < 20; a++) { g[a] = 0; for (int c : core) g[a] -= log_odds[a][c] / 5; mean += p[a] * g[a]; }
    for (int a = 0; a < 20; a++) var += p[a] * (g[a] - mean) * (g[a] - mean);
    for (int a = 0; a < 20; a++) gappy[a] = (float)((g[a] - mean) / std::sqrt(var));
    gappy[20] = 0;
}

void ResidueModel::embed_at(double time, float half[21][20]) const {
    for (int b = 0; b < 20; b++) half[20][b] = (float)std::sqrt(p[b]);
    for (int a = 0; a < 20; a++) for (int b = 0; b < 20; b++) {
        double s = 0;
        for (int k = 0; k < 20; k++) s += vec_[a][k] * vec_[b][k] * std::pow(std::max(eig_[k], 1e-6), time / 2);
        half[a][b] = (float)(s / std::sqrt(p[a]) * std::pow(p[a] / whole[a], tilt));
    }
}

void ResidueModel::table_at(double time, float score[21][21]) const {
    float h[21][20];
    embed_at(time, h);
    for (int a = 0; a < 21; a++) for (int b = 0; b < 21; b++) {
        double s = 0;
        for (int k = 0; k < 20; k++) s += (double)h[a][k] * h[b][k];
        score[a][b] = a < 20 && b < 20 ? (float)std::log(std::max(s, 0.01)) : 0.f;
    }
}
