#pragma once

#include <vector>

#include "compop/core/blocksparse.hpp" // SecRange
#include "compop/core/quantum_number.hpp"
#include "compop/core/symmetry.hpp"

namespace compop {

// The dot-extended basis of a renormalized block: the block combined with the centre site — block
// x site on the system side (the block is the more significant factor), site x block on the
// environment side. Every layer that resolves a (block state, dot state) pair into a basis index
// goes through the layout below instead of writing the arithmetic out, and every layer that needs
// the sectors of the combined basis goes through couple().

// How a (block state, dot state) pair maps to a flat basis index. This is the layout the whole
// engine indexes: sys = x * n_dot + d, env = d * blockDim + x.
struct DotLayout {
    int ndot = 4;
    int blockDim = 0;
    bool sysSide = true;

    // Number of (block state, dot state) pairs.
    int dim() const { return ndot * blockDim; }
    // Flat index of block state x and dot state d.
    int flat(int x, int d) const { return sysSide ? x * ndot + d : d * blockDim + x; }
};

// One sector of the dot-extended basis: block sector `bsec` combined with dot state `dot` into
// the label `q`, occupying the `len` flat indices start, start + stride, start + 2*stride, ...
// In U1 mode one (bsec, dot) pair gives exactly one entry; in SU2 mode it gives one entry per
// total spin the triangle allows (two, for a block of nonzero spin combined with the dot doublet).
struct CoupledEntry {
    int bsec = 0;
    int dot = 0;
    SZ q;
    int start = 0;
    int stride = 1;
    int len = 0;
};

// The dot-extended basis: its entries, its layout, and where a block sector's entries start.
struct CoupledBasis {
    std::vector<CoupledEntry> e;
    std::vector<int> first_of_bsec; // index into e of the first entry of each block sector
    DotLayout lay;
    int dim = 0;

    // The layout's flat index of block state x and dot state d.
    int flat(int x, int d) const { return lay.flat(x, d); }
};

// The 16-slot index of a dot pair (sys dot c1, env dot c2) in a DotBlockVec, and how many of
// the slots a mode uses: all sixteen in U1 mode, the first nine in SU2 mode (three multiplets).
inline int dot_pair(int c1, int c2) {
    return c1 * n_dot_states() + c2;
}
inline int n_dot_pairs() {
    const int n = n_dot_states();
    return n * n;
}

// Does the quadruple (sys block sector, sys dot, env dot, env block sector) carry a block of the
// target sector?
//   U1:  the four labels add up to the target.
//   SU2: some total spin of the sys coupling and some of the env coupling fuse to the target —
//        which ones, i.e. the block structure inside the quadruple, is the coupled table's job.
bool dot_pair_couples(const SZ& lq, int c1, int c2, const SZ& rq, const SZ& target);

// The recoupling scalar of one (source block, dot transition) → output block GEMM of a
// block ⊗ dot contribution: the block operator of rank k_src maps block sector srcKet → srcBra,
// the dot operator of rank k_dot maps dot state b → a, and their coupled product of rank k_out
// maps the coupled sector outKet → outBra. The coupling order is spatial: block first on the
// system side (block ⊗ dot), dot first on the environment side (dot ⊗ block). Exactly 1.0 in U1
// mode (a Kronecker product is a plain product); f1 in SU2 mode. Ranks doubled.
double block_dot_factor(int two_k_src,
                        int two_k_dot,
                        int two_k_out,
                        const SZ& srcBra,
                        const SZ& srcKet,
                        int a,
                        int b,
                        const SZ& outBra,
                        const SZ& outKet,
                        bool sysSide);

// The recoupling scalar of one matvec chain Ψ(l, r) → σ(l', r') of a µ-term whose sys and env
// operators have rank k and couple to a scalar, in the target sector. Exactly 1.0 in U1 mode; f2
// in SU2 mode. It depends on the contracted sectors l and r as well as on l' and r', so it cannot
// be folded into a weight that a summed intermediate carries: the SU(2) plan applies it as part of the
// weight of each chain's reduction into σ, and both GEMM stages run with alpha 1.
double term_factor(int two_k, const SZ& lBra, const SZ& lKet, const SZ& rBra, const SZ& rKet, const SZ& target);

// The dot-extended basis of a block whose sector ranges are `blockSecs` (blockDim states in
// total). U1 mode: one entry per (block sector, dot state), block sectors outermost, at the indices of
// the flat layout. SU2 mode: the coupled sectors in label order, the entries of one sector in
// (block sector, dot) order, with stride 1.
CoupledBasis couple(const std::vector<SecRange>& blockSecs, int blockDim, bool sysSide);

// The same from a block's per-state label list (sector-ordered, as every renormalized basis is).
CoupledBasis couple(const std::vector<SZ>& blockQn, bool sysSide);

// The label of every state of the dot-extended basis, in flat-index order — the `qn` vector the
// decimation and the dot-operator builds carry. U1 mode only: in SU2 mode a basis index is a
// multiplet and a coupled sector's states are not in bijection with (block state, dot state).
std::vector<SZ> coupled_labels(const CoupledBasis& cb);

} // namespace compop
