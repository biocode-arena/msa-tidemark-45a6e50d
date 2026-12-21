# Tidemark 1.0.0

Multiple alignment of protein families on the CPU. C++17, no dependencies beyond the compiler and POSIX threads.

## Algorithm

Tidemark aligns all pairs with a pair hidden Markov model, re-aligns them with column profiles built from third sequences only, adds transitive support, and assembles one alignment along a guide tree.

1. **Residue model.** The 20x20 joint pair probabilities q(a,b) were fitted by `train/fit_scores.py` on the upper-case columns of the supplied development references. The fit combines observed pair counts with a log-linear prior whose covariates are laboratory measurements (side-chain volume, octanol transfer energy, helix and strand stability), formal charge, simple chemistry flags and genetic-code distance. No published substitution matrix, no trained aligner parameters and no pretrained weights are used. Scores are log odds; half of the log enrichment of a residue in core columns over whole sequences is added (`tilt`).
2. **Pair HMM.** Five states: match, short and long insert in either sequence. An insert in x may be followed directly by one in y. Terminal overhangs have their own low cost. Half of the ensemble uses a global/overlap setting, half a local one. Gap costs vary with a smoothed loop tendency of nearby residues. Forward and backward run row by row in single precision with 8-lane vectors and exact power-of-two scaling. If the forward and backward totals of a pair differ by more than 0.002 nats, a path was lost to underflow and the pair is redone in double precision.
3. **Parameter ensemble.** Four settings (the centre and three points of a fixed low-discrepancy cloud) are averaged, so results do not hinge on one setting. There is no random number generator.
4. **Cavity-profile round.** Each residue gets a profile: itself plus the residues that other sequences place on it, weighted by posterior and tree weight. For a pair (x,y) the evidence exchanged between x and y is removed first, so a pair never reinforces its own first guess. Sequences beyond the point where x and y meet in the guide tree count 0.6. The total weight of others saturates at four times that of the residue itself. Profiles are averaged in an embedding h with h(a).h(b) = odds(a,b), taken from the matrix square root of the pair model, which keeps profile scores on the scale of residue scores. Gaps are cheaper beside residues the rest of the family leaves unpaired. The pair model is updated with the family's own confident pairs, limited to half the weight of the prior. All pairs are then re-aligned.
5. **Transitive support.** Two passes of weighted probabilistic consistency through at most 40 intermediates per pair.
6. **Assembly.** Average-linkage tree on expected matched fraction; branch-length sequence weights; progressive maximum-support alignment without gap penalties; then every tree edge is cut and re-joined until no cut improves the total support (at most 10 sweeps).

## Workflow

Input: unaligned protein FASTA. Output: aligned FASTA in input order with `-` for gaps and the original letters and headers.

| Stage | File |
|---|---|
| build both binaries (AVX2+FMA and portable) | `build.sh` |
| choose the binary for the machine | `run.sh` |
| command line, single-sequence case, output rows | `src/main.cpp` |
| FASTA reading and writing | `src/fasta.cpp` |
| defaults and `key=value` overrides | `src/options.cpp`, `src/common.h` |
| load and transform the residue model | `src/residue_model.cpp`, `params/pair_model.txt` |
| stage order, ensemble, cavity profiles, family adaptation | `src/pipeline.cpp` |
| emission, forward, backward, double precision fallback | `src/pair_hmm.cpp` |
| tree, weights, transitive support, assembly, refinement | `src/assemble.cpp` |
| regenerate `params/pair_model.txt` from development references (not used at run time) | `train/fit_scores.py` |

Order at run time: `run.sh in.fasta out.afa threads` -> residue posteriors -> cavity-profile posteriors -> transitive support -> assembly -> `out.afa`. Setting the environment variable `TIDEMARK_TIMES` prints stage times to stderr.

## References

Cited from general knowledge; nothing was looked up or downloaded during development, and no code was copied.

- Durbin, Eddy, Krogh, Mitchison (1998) Biological Sequence Analysis: pair HMMs, forward-backward.
- Notredame, Higgins, Heringa (2000) T-Coffee: consistency between pairwise alignments.
- Do, Mahabhashyam, Brudno, Batzoglou (2005) ProbCons: probabilistic consistency, maximum expected accuracy.
- Liu, Schmidt, Maskell (2010) MSAProbs: weighted consistency.
- Soding (2005) HHsearch: odds-type column-column score.
- Thompson, Higgins, Gibson (1994) CLUSTAL W: tree-based sequence weights, residue-dependent gaps.
- Zamyatnin (1972) volumes; Fauchere and Pliska (1983) octanol transfer; Pace and Scholtz (1998) helix scale; Minor and Kim (1994) strand scale: covariates of the prior, entered from memory and rounded. The proline helix and strand values were set by hand to bounded values.
- Thompson, Koehl, Ripp, Poch (2005) BAliBASE 3: style of the development references.

## Development results

Data: only the eight supplied families in `../dev/mini` (BB11001-BB11008; 4 to 14 sequences, 52 to 540 residues). Machine: AMD EPYC 7543, 8 threads, g++ 15.3.

**Shipped tool, official scorer.** Fresh copy, `sh build.sh`, `run.sh <family>/in.fasta <out>/<family>/out.afa 8`, then `score.score_run` from `../score.py`:

| Family | TC | SP |
|---|---|---|
| BB11001 | 1.0000 | 1.0000 |
| BB11002 | 0.0000 | 0.7500 |
| BB11003 | 0.6356 | 0.7706 |
| BB11004 | 0.6576 | 0.7618 |
| BB11005 | 0.2727 | 0.6718 |
| BB11006 | 0.4792 | 0.5938 |
| BB11007 | 0.6620 | 0.8734 |
| BB11008 | 0.7143 | 0.7789 |
| **mean** | **0.5527** | **0.7750** |

These figures are optimistic: the shipped residue model was fitted on the same families.

**Leave-one-family-out residue model** (`train/fit_scores.py ../dev/mini out.txt <family>`, each family scored with the model that never saw it): mean **TC 0.5424, SP 0.7684**. This is the fairer figure, but the roughly 30 option values were still chosen on these eight families, so some optimism remains.

BB11002 has TC 0 because one sequence with two SH3 domains is placed on the other domain than in the reference; all other sequence pairs of that family are fully correct.

**Ablation.** Leave-one-family-out models, mean of TC and SP over full families and 56 fixed subsets of them (base 0.6505), change in points:

| Change | Points | Families better-worse |
|---|---|---|
| no cavity-profile round | -5.67 | 1-7 |
| no transitive support | -1.33 | 1-7 |
| one setting instead of an ensemble of four | -1.07 | 2-5 |
| no background tilt | -1.02 | 2-6 |
| no down-weighting beyond the meeting point | -0.72 | 3-5 |
| no neighbour context | -0.42 | 2-5 |
| global only / local only | -0.37 / -0.14 | 3-5 / 2-6 |
| no refinement | -0.34 | 6-2 |
| no loop term | -0.14 | 4-4 |
| no family adaptation | -0.13 | 3-5 |
| no occupancy-dependent gaps | +0.01 | 5-3 |

Differences below about 0.5 points are within the noise of this small set. The last few rows are therefore not supported by the data; the features were kept because they are neutral here.

**More relatives help.** The same subsets scored inside the full-family alignment instead of alone: better SP in seven of eight families (for example BB11005 0.503 -> 0.641); worse in BB11002 (0.811 -> 0.770).

**Tried and dropped**, because held-out quality did not improve: weighting ensemble members by likelihood (-1.9 to -7 points); hydrophobicity, helix, strand and loop tracks as extra match scores (every weight tried was worse); conditional (discriminative) refinement of the residue scores (training objective rose, held-out quality flat or worse); matrices at several divergences; a second profile round; a minimum support for matches (-2.3 points at 0.05).

**Run time and memory** (fresh build, all eight families one after another, three repeats): 1.03-1.07 s on 1 thread, 0.62-0.64 s on 2, 0.41 s on 4, 0.33-0.36 s on 8. Largest family (BB11005, 14 sequences): 0.57 s and 21 MB on 1 thread, 0.16 s and 45 MB on 8.

**Correctness checks.** Output was byte-identical on 1 and 8 threads for all runs compared, and between the AVX2 and portable binaries for BB11003, BB11005 and BB11007. The vector code agreed with the independent double precision version to 2.2e-6 in every posterior over 128 development pair runs. No development pair needed the fallback; it was exercised by multiplying scores by 4 and 9 on development pairs, where affected pairs were flagged and unflagged ones held no invalid values. Address and undefined-behaviour sanitizers were clean on all eight families, the thread sanitizer on BB11002. One-sequence, two-sequence, lower-case and CRLF inputs (cut from BB11001) gave valid output.

The benchmark, tuning and checking helpers were kept outside the submitted directory.

**Not measured.** Comparison with other aligners: none was available here or allowed. Families with more than 14 sequences, sequences longer than 540 residues, families above about 40% identity, and fragment-rich or repeat-rich sets: the development data hold none and creating test cases was not permitted. Speed and memory at such sizes are therefore estimates only (see Limits). GPU: not supported.

## Limits

- Tuned on eight families of very low identity. Behaviour on closer, larger or more uneven families is expected from the design, not measured.
- Work grows with the square of the number of sequences times the square of their length; transitive support grows with the cube of the number of sequences up to 42 sequences and with the square beyond. Pair posteriors are kept in memory for all pairs: roughly 40 bytes per residue per partner sequence, twice that at the peak (estimate). Several hundred sequences should be practical; several thousand are not.
- When the summed pair matrices exceed 1.5e10 cells the ensemble shrinks to two settings, above 6e10 to one with a coarser posterior cutoff. Forcing the smaller ensembles on development data cost 0.5 to 0.7 points.
- Dynamic programming matrices take 16 bytes per cell per working thread; fewer threads are used when they would together exceed about 10 GB. One pair must fit in memory by itself.
- One order of domains is assumed. With repeated domains the choice of copy can be wrong, as in BB11002.
- Letters outside the 20 amino acids score neutrally, except B, Z, U, O and J, which are read as D, E, C, K and L. They are written back unchanged.
- CPU and protein input only.
