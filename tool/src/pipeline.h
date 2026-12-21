// Tidemark - the whole method for one family.
#pragma once
#include "assemble.h"
#include "common.h"
#include "residue_model.h"
#include <functional>
#include <vector>

// Optional view of the pair maps: stage 0 = final posteriors, 1 = after transitive support.
typedef std::function<void(int stage, const PairMaps&)> MapObserver;

// Returns column[s][i] for residue i of sequence s; needs at least two sequences.
std::vector<std::vector<int>> align_family(const std::vector<Sequence>& seqs, ResidueModel& rm, const Options& o,
                                           int threads, int& width, const MapObserver& watch = MapObserver());
