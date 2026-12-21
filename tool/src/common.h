// Tidemark - shared types and small utilities.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

struct Sequence {
    std::string name;            // complete header line
    std::string text;            // residues as supplied
    std::vector<uint8_t> code;   // 0..19 residue class, 20 = unknown
    int size() const { return (int)code.size(); }
};

// Every tunable number of the method.  Defaults live in options.cpp.
struct Options {
    // pair hidden Markov model, natural-log units
    double temper, bias;              // emission = exp(temper*score + bias)
    double open1, ext1, open2, ext2;  // short and long gap states
    double cross;                     // insert-in-x followed by insert-in-y
    double tail_open, tail_ext;       // terminal overhangs
    double both_tails;                // extra cost when both sequences overhang at one end
    double local_open, local_mix;     // second (local) variant and its share
    double context; int context_w;    // diagonal neighbour support
    double loop;                      // residue dependent gap placement
    int members; double spread;       // size and width of the parameter ensemble
    // profile round
    int rounds;                       // number of profile re-estimation rounds
    double prof_weight, prof_self, prof_time, prof_temper, prof_bias, prof_gap, prof_keep;
    double prof_cap;                  // ceiling on the joint weight of all other sequences
    double adapt;                     // prior pairs behind the family's own residue statistics, 0 = off
    double tilt;                      // how far core enrichment of a residue raises its scores
    double prof_far;                  // weight of profile evidence from beyond the partner's branch
    double time;                      // matrix divergence for the first round
    // consistency and assembly
    double cutoff;                    // smallest posterior kept
    int relax; int relax_max;         // transitive passes; most intermediates used per pair
    double weight_pow;                // exponent on tree weights
    int refine;                       // most refinement sweeps over the tree edges
    int careful;                      // 1 forces double precision everywhere
    double economy;                   // summed pair cells above which the ensemble shrinks
    double cell_budget;               // matrix cells in flight over all threads, 16 bytes each
};
Options default_options();
bool set_option(Options& o, const std::string& key, const std::string& value);

template <class F>
void parallel_for(int n, int threads, F fn) {   // fn(index, worker)
    if (threads > n) threads = n;
    if (threads <= 1) { for (int i = 0; i < n; i++) fn(i, 0); return; }
    std::atomic<int> next(0);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
        pool.emplace_back([&, t] { for (int i; (i = next.fetch_add(1)) < n;) fn(i, t); });
    for (auto& th : pool) th.join();
}

std::vector<Sequence> read_fasta(const std::string& path);
void write_fasta(const std::string& path, const std::vector<std::string>& names, const std::vector<std::string>& rows);
int residue_code(char c);
