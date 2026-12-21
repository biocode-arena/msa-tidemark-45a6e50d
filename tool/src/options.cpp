// Tidemark - default settings, all chosen on the supplied development families.
#include "common.h"
#include <cstdlib>

Options default_options() {
    Options o;
    o.temper = 1.0;  o.bias = -0.05;  o.time = 1.0;
    o.open1 = -4.0;  o.ext1 = -0.9;
    o.open2 = -6.5;  o.ext2 = -0.04;
    o.cross = -2.7;
    o.tail_open = -3.0; o.tail_ext = -0.01; o.both_tails = -1.0;
    o.local_open = -5.0; o.local_mix = 0.5;
    o.context = 0.1; o.context_w = 3;
    o.loop = 0.3;
    o.members = 4; o.spread = 1.0;
    o.rounds = 1;
    o.prof_weight = 0.6; o.prof_self = 1.0; o.prof_far = 0.6; o.prof_keep = 0.2;
    o.prof_time = 1.0; o.prof_temper = 1.1; o.prof_bias = 0.03;
    o.prof_gap = 1.0; o.prof_cap = 4.0; o.adapt = 8000.0; o.tilt = 0.5;
    o.cutoff = 0.01;
    o.relax = 2; o.relax_max = 40;
    o.weight_pow = 1.0;
    o.refine = 10;
    o.careful = 0;
    o.economy = 1.5e10;
    o.cell_budget = 6e8;
    return o;
}

bool set_option(Options& o, const std::string& k, const std::string& v) {
    struct D { const char* n; double* p; };
    struct I { const char* n; int* p; };
    const D ds[] = {{"temper", &o.temper}, {"bias", &o.bias}, {"time", &o.time}, {"open1", &o.open1}, {"ext1", &o.ext1},
        {"open2", &o.open2}, {"ext2", &o.ext2}, {"cross", &o.cross}, {"tail_open", &o.tail_open},
        {"tail_ext", &o.tail_ext}, {"both_tails", &o.both_tails}, {"local_open", &o.local_open},
        {"local_mix", &o.local_mix}, {"context", &o.context}, {"loop", &o.loop}, {"spread", &o.spread},
        {"prof_weight", &o.prof_weight}, {"prof_self", &o.prof_self}, {"prof_far", &o.prof_far},
        {"prof_keep", &o.prof_keep}, {"prof_time", &o.prof_time}, {"prof_temper", &o.prof_temper},
        {"prof_bias", &o.prof_bias}, {"prof_gap", &o.prof_gap}, {"prof_cap", &o.prof_cap}, {"adapt", &o.adapt}, {"tilt", &o.tilt},
        {"cutoff", &o.cutoff}, {"weight_pow", &o.weight_pow}, {"cell_budget", &o.cell_budget}, {"economy", &o.economy}};
    const I is[] = {{"context_w", &o.context_w}, {"members", &o.members}, {"rounds", &o.rounds}, {"relax", &o.relax},
        {"relax_max", &o.relax_max}, {"refine", &o.refine}, {"careful", &o.careful}};
    for (auto& d : ds) if (k == d.n) { *d.p = atof(v.c_str()); return true; }
    for (auto& i : is) if (k == i.n) { *i.p = atoi(v.c_str()); return true; }
    return false;
}
