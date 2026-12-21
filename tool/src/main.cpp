// Tidemark - command line driver.
#include "common.h"
#include "pipeline.h"
#include "residue_model.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

int main(int argc, char** argv) {
    try {
        if (argc < 5) { fprintf(stderr, "usage: tidemark <pair_model.txt> <in.fasta> <out.afa> <threads> [key=value ...]\n"); return 2; }
        Options o = default_options();
        for (int i = 5; i < argc; i++) {
            std::string kv = argv[i];
            size_t e = kv.find('=');
            if (e == std::string::npos || !set_option(o, kv.substr(0, e), kv.substr(e + 1))) throw std::runtime_error("unknown option " + kv);
        }
        ResidueModel rm;
        rm.load(argv[1], o.tilt);
        auto seqs = read_fasta(argv[2]);
        if (seqs.empty()) throw std::runtime_error("no sequences in input");
        const int threads = std::max(1, std::min(256, atoi(argv[4])));
        int width = 0;
        std::vector<std::vector<int>> col;
        if (seqs.size() == 1) {
            width = seqs[0].size();
            col.resize(1);
            for (int i = 0; i < width; i++) col[0].push_back(i);
        } else {
            col = align_family(seqs, rm, o, threads, width);
        }
        std::vector<std::string> names, rows;
        for (size_t s = 0; s < seqs.size(); s++) {
            std::string r(width, '-');
            for (int i = 0; i < seqs[s].size(); i++) r[col[s][i]] = seqs[s].text[i];
            names.push_back(seqs[s].name);
            rows.push_back(r);
        }
        write_fasta(argv[3], names, rows);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "tidemark: %s\n", e.what());
        return 1;
    }
}
