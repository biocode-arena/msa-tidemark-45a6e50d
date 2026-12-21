// Tidemark - from pair posteriors to one multiple alignment.
#pragma once
#include "common.h"
#include "pair_hmm.h"
#include <vector>

struct PairMaps {                      // directed store: at(x,y) has rows = residues of x
    int n = 0;
    std::vector<SparseMap> m;
    void init(int k) { n = k; m.assign((size_t)k * k, SparseMap()); }
    SparseMap& at(int x, int y) { return m[(size_t)x * n + y]; }
    const SparseMap& at(int x, int y) const { return m[(size_t)x * n + y]; }
};

struct Join { int left, right; double height; };   // nodes 0..n-1 are leaves, n+k is join k
struct Tree { int n = 0; std::vector<Join> joins; };

std::vector<double> similarity(const PairMaps& pm, const std::vector<int>& len);  // n*n, 0..1
Tree build_tree(const std::vector<double>& sim, int n);
std::vector<double> leaf_weights(const Tree& t, double power);                   // mean one
std::vector<int> meeting_joins(const Tree& t);                                     // n*n, join index where two leaves meet
void relax(PairMaps& pm, const std::vector<int>& len, const std::vector<double>& weight,
           const std::vector<double>& sim, const Options& o, int threads);
// column[s][i] = alignment column of residue i of sequence s
std::vector<std::vector<int>> assemble(const PairMaps& pm, const std::vector<int>& len, const Tree& t,
                                       const std::vector<double>& weight, const Options& o, int threads, int& width);
