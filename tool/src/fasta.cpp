// Tidemark - FASTA input and output.
#include "common.h"
#include <cstdio>
#include <fstream>
#include <stdexcept>

static const char ORDER[] = "ACDEFGHIKLMNPQRSTVWY";

int residue_code(char c) {
    if (c >= 'a' && c <= 'z') c -= 32;
    for (int i = 0; i < 20; i++) if (ORDER[i] == c) return i;
    if (c == 'B') return residue_code('D');
    if (c == 'Z') return residue_code('E');
    if (c == 'U') return residue_code('C');
    if (c == 'O') return residue_code('K');
    if (c == 'J') return residue_code('L');
    return 20;
}

std::vector<Sequence> read_fasta(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Sequence> out;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (unsigned char)line.back() <= ' ') line.pop_back();
        size_t s = 0;
        while (s < line.size() && (unsigned char)line[s] <= ' ') s++;
        if (s) line.erase(0, s);
        if (line.empty()) continue;
        if (line[0] == '>') { Sequence q; q.name = line.substr(1); out.push_back(q); continue; }
        if (out.empty()) throw std::runtime_error("sequence data before first header");
        for (char c : line) {
            if ((unsigned char)c <= ' ' || c == '-' || c == '.' || c == '~' || c == '+' || c == '#') continue;
            out.back().text += c;
            out.back().code.push_back((uint8_t)residue_code(c));
        }
    }
    return out;
}

void write_fasta(const std::string& path, const std::vector<std::string>& names, const std::vector<std::string>& rows) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    for (size_t i = 0; i < rows.size(); i++) {
        fprintf(f, ">%s\n", names[i].c_str());
        for (size_t p = 0; p < rows[i].size(); p += 80) {
            size_t n = std::min<size_t>(80, rows[i].size() - p);
            fwrite(rows[i].data() + p, 1, n, f);
            fputc('\n', f);
        }
        if (rows[i].empty()) fputc('\n', f);
    }
    if (fclose(f)) throw std::runtime_error("write failure on " + path);
}
