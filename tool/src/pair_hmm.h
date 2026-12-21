// Tidemark - posterior match probabilities for one pair of sequences.
#pragma once
#include "common.h"
#include "residue_model.h"
#include <vector>

struct SparseMap {               // rows: residues of the first sequence
    std::vector<uint32_t> start; // size rows+1
    std::vector<uint32_t> col;
    std::vector<float> val;
    int rows() const { return (int)start.size() - 1; }
};
SparseMap transpose(const SparseMap& m, int cols);

struct GapModel { float open1, ext1, open2, ext2, cross1, cross2, tail_open, tail_ext, both; };

struct Workspace {               // per-thread scratch, grown on demand
    std::vector<float> emit, fwd, post, raw, lines, xprof, yprof;
    std::vector<int> shift;      // exponent of each stored forward row
    double total = 0; int total_shift = 0;
};

// ws.emit holds lx*stride emission odds.  forward() fills ws.fwd; backward() must
// follow with the same arguments and adds share*posterior to ws.post.  Each returns
// its own log partition function.  Single precision spans about 87 nats per row;
// if a path was lost to underflow the two values differ, and the pair has to go
// through careful(), a plain double precision version of both passes.
double forward(Workspace& ws, int lx, int ly, int stride, const GapModel& g, const float* loop_x, const float* loop_y);
double backward(Workspace& ws, int lx, int ly, int stride, const GapModel& g, const float* loop_x, const float* loop_y, float share);
void careful(Workspace& ws, int lx, int ly, int stride, const GapModel& g, const float* loop_x, const float* loop_y, float share);
// Raw log scores go to ws.raw; set_emission turns them into ws.emit for one setting.
void raw_from_residues(Workspace& ws, const Sequence& x, const Sequence& y, int stride, const float table[21][21]);
void raw_from_profiles(Workspace& ws, int lx, int ly, int stride);
void set_emission(Workspace& ws, int lx, int ly, int stride, double temper, double bias, double context, int width);
SparseMap harvest(const Workspace& ws, int lx, int ly, int stride, float cutoff);
inline int stride_for(int ly) { return (ly + 2 + 15) / 8 * 8; }
