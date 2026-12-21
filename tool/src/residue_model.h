// Tidemark - residue pair statistics and their powers.
#pragma once
#include <string>
#include <vector>

struct ResidueModel {
    double q[20][20];        // joint pair probabilities fitted on development cores
    double p[20];            // marginals
    double whole[20];        // composition of complete sequences
    double tilt = 0;         // exponent on p/whole, the core enrichment of a residue
    float log_odds[21][21];  // log q/(p p); index 20 (unknown) scores zero
    float gappy[21];         // centred loop tendency of each residue
    void load(const std::string& path, double tilt);
    // Posterior mean pair model after seeing `pairs` weighted residue pairs, the
    // current model counting as `prior` pairs.
    ResidueModel updated(const double counts[20][20], double prior) const;
    // Same statistics at a relative divergence `time` (1 = as fitted).
    void table_at(double time, float score[21][21]) const;   // log odds
    void embed_at(double time, float half[21][20]) const;    // half[a].half[b] = odds(a,b)
private:
    void refresh();
    double eig_[20], vec_[20][20];
};
