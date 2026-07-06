#include "qops/comp.hpp"

#include "common/rssmark.hpp"  // RSS peak marks — the fh+plan transient (the true VmHWM peak)
#include "common/site.hpp"  // make_site_operators (centre-site parity dot for the relocated coupling)

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <limits>
#include <vector>

#include "qops/bsprof.hpp"
#include "common/cprof.hpp"
#include "qops/cuda_gemm.hpp"  // gpu_res_release_buffers (free the grow pool before the matvec build)

namespace { namespace fbprof {
// CompBatched::build timing (DMRG_QOPS_PROF): the µ-term expansion + scaledOL pre-fold + sort that
// produce the block-sparse matvec/plan inputs (terms + scaledOL). Reported per bond as [COMPB].
double t_bld_terms = 0;
inline bool on() { static const bool e = std::getenv("DMRG_QOPS_PROF") != nullptr; return e; }
inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}}  // namespace ::fbprof

namespace dmrg {


CompH build_comp(const RenormBlock& Lb, int c1, const RenormBlock& Rb, int c2,
                   const Integrals& ints, int n_elec, int two_sz, bool sys_normal, bool comp_shell) {
    CompH h;
    h.target = SZ{n_elec, two_sz};
    // sys externals = env orbitals {c2}∪R; env externals = sys orbitals L∪{c1}.
    std::vector<int> sysExt = {c2};
    for (int o : Rb.e.orbs) sysExt.push_back(o);
    std::vector<int> envExt = Lb.e.orbs;
    envExt.push_back(c1);
    // comp_shell (GPU path only): build the complementary-op facs as zero-filled SHELLS — the GPU forms
    // their values IN d_op from the recipe below, so the ~O(K³) host bs_axpy consolidation (the bulk of
    // build_comp) is skipped. The comp-op DATA is then never read on the host (apply_bs would see zeros),
    // so this is valid ONLY when the matvec runs on the device (GpuCompBs). The trivial identity-extension
    // facs (single stored op) stay materialized + uploaded (see build_{sys,env}_dotblocks). Structure
    // (dims/sectors/(bra,ket)) is unchanged, so the plan + the forming recipe are identical to the
    // materialized build. comp_shell=false ⇒ full host materialization (the CPU-path / oracle build).
    { CProfScope _s("build/sys");
      h.sys = build_sys_dotblocks(Lb, c1, ints, sysExt, /*with_factors=*/true, sys_normal, /*both=*/false,
                                  nullptr, nullptr, false, false, false, false, comp_shell); }
    { CProfScope _e("build/env");
      h.env = build_env_dotblocks(Rb, c2, ints, envExt, /*with_factors=*/true, sys_normal, /*both=*/false,
                                  /*only_h=*/false, nullptr, nullptr, false, false, false, false, comp_shell); }
    // Stage 3: build the comp-S device-forming recipe (per comp-S output block: Σ w·op(src) from the
    // stored ops). The host comp-S (h.sys/env.S) stays as the plan STRUCTURE + the CPU apply_bs reference;
    // make_gpu_comp_plan_bs uses comp_forms to FORM those blocks on the device instead of uploading them.
    { CProfScope _csf("build/compS-form");
        const auto fs = build_comp_S_forming(Lb, c1, ints, sysExt, /*sys=*/true, h.sys.S, h.comp_src);
        h.comp_forms.insert(fs.begin(), fs.end());
        const auto fe = build_comp_S_forming(Rb, c2, ints, envExt, /*sys=*/false, h.env.S, h.comp_src);
        h.comp_forms.insert(fe.begin(), fe.end());
    }
    { CProfScope _cpqf("build/compPQ-form");
        // comp-P/Q live on ONE side only (build_{sys,env}_dotblocks builds them on the complementary
        // block): sys_normal ⇒ env carries P/Q, else sys does. Form whichever side was built.
        const auto fpq = sys_normal
            ? build_comp_PQ_forming(Rb, c2, ints, envExt, /*sys=*/false, h.env.P, h.env.Q, h.comp_src)
            : build_comp_PQ_forming(Lb, c1, ints, sysExt, /*sys=*/true, h.sys.P, h.sys.Q, h.comp_src);
        h.comp_forms.insert(fpq.begin(), fpq.end());
    }
    CProfScope _asm("build/assembly");  // secs setup + the sys⊗env μ-term emission (to fn return)
    h.ML = h.sys.M;
    h.MR = h.env.M;
    h.NL.resize(h.ML);
    for (int l = 0; l < h.ML; ++l) h.NL[l] = h.sys.qn[l * 4].n;  // dot |0> at a=0
    // Sector ranges of the L block (qn_L(l) = sys.qn[l*4]) and R block (qn_R(r) = env.qn[r]) —
    // the bases the block-sparse O^L / O^R factors live on.
    std::vector<SZ> lq(h.ML), rq(h.MR);
    for (int l = 0; l < h.ML; ++l) lq[l] = h.sys.qn[l * 4];
    for (int r = 0; r < h.MR; ++r) rq[r] = h.env.qn[r];
    h.sysSecs = sector_ranges(lq);
    h.envSecs = sector_ranges(rq);

    // sys⊗env factor product → Quad. contract + optional h.c. Fac::ptr() is borrow-transparent
    // (RC1): a borrow-fac contributes the STORED operator pointer — the plan's add_op dedups by
    // host pointer, so every fac sharing a stored block uploads it once.
    auto emit = [&](const std::vector<Fac>& sf, const std::vector<Fac>& ef, double sign,
                    bool odd, bool with_hc) {
        for (const Fac& s : sf)
            for (const Fac& e : ef) {
                const double c = sign * s.coeff * e.coeff;
                h.mu.push_back({s.ptr(), &s.dot, &e.dot, e.ptr(), c, false, odd});
                if (with_hc) h.mu.push_back({s.ptr(), &s.dot, &e.dot, e.ptr(), c, true, odd});
            }
    };

    // H^S ⊗ 1  and  1 ⊗ H^E (one side identity → null operators)
    for (const Fac& s : h.sys.H.facs)
        h.mu.push_back({s.ptr(), &s.dot, nullptr, nullptr, s.coeff, false, false});
    for (const Fac& e : h.env.H.facs)
        h.mu.push_back({nullptr, nullptr, &e.dot, e.ptr(), e.coeff, false, false});

    // complementary-operator-faithful Lb↔c1 internal coupling (1-index a†·S and S·a†, 2-index A·comp_P and B·comp_Q),
    // relocated out of the folded H (gated off the matvec build in build_sys_dotblocks). Every O^L
    // REUSES one of Lb's STORED operators (cre/S/A/B) — disk-streamable, never a copy/transpose/
    // parity-scaled block. The per-bond work is only the 4×4 c1 dots (owned by h.mu_dots) + flags:
    // the fold's bs_transpose partner is the hc=true Quad (apply transposes O^L and O^C1); the sys
    // JW parity that the fold baked into the block (·PX) is carried by odd=true + the dot's oP
    // column-scale (odd negates (l,c1) by (-1)^{N_L+N_c1}; dot·oP adds (-1)^{N_c1} ⇒ net (-1)^{N_L}
    // = the PX block-scale). A·P/B·Q are even (odd=false). Same total operator as the fold.
    {
        const ExplicitBlock dpc1 = build_explicit_block({c1});
        const DenseMatrix oP = make_site_operators().parity.to_dense();
        // a†_i^Lb · S^c1  (i ∈ Lb): OL = raw Lb.cre[a], OC1 = comp_S·oP, odd=true (+ hc partner)
        for (int a = 0; a < static_cast<int>(Lb.e.orbs.size()); ++a)
            for (int s = 0; s < 2; ++s) {
                const BlockSparseOp* cre = &Lb.cre[a][s];
                h.mu_dots.push_back(matmul(comp_S(dpc1, ints, Lb.e.orbs[a], s), oP));
                const DenseMatrix* d = &h.mu_dots.back();
                h.mu.push_back({cre, d, nullptr, nullptr, 1.0, false, true});
                h.mu.push_back({cre, d, nullptr, nullptr, 1.0, true, true});
            }
        // S^Lb · a†^c1  (the S_p term, coeff −1): OL = raw Lb.S[c1], OC1 = a†_c1·oP, odd=true
        for (int s = 0; s < 2; ++s) {
            const BlockSparseOp* S = &Lb.S.m.at({c1, s});
            h.mu_dots.push_back(matmul(dpc1.cre[0][s], oP));
            const DenseMatrix* d = &h.mu_dots.back();
            h.mu.push_back({S, d, nullptr, nullptr, -1.0, false, true});
            h.mu.push_back({S, d, nullptr, nullptr, -1.0, true, true});
        }
        // A^Lb · comp_P^c1  and  B^Lb · comp_Q^c1  (even, odd=false; A·P h.c. via hc=true).
        // Base-only store (M2d), mirroring the 2-index family emission below: the (q,p) term of
        // the full ordered sum equals the (p,q) one for A·P (A_qp=−A_pq AND P^c1_qp=−P^c1_pq ⇒ ×2)
        // and its h.c. for B·Q (B_qp=B_pq^T, Q^c1_qp=Q^c1_pq^T ⇒ the hc=true Quad). Diagonal μ:
        // A_ii^{ss}=0 (skip); B_ii^{ss}·Q_ii^{ss} appears once (self-hermitian, no hc entry).
        for (int gi : Lb.e.orbs)
            for (int gj : Lb.e.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = gi * 2 + s, mj = gj * 2 + t;
                        if (mi > mj) continue;  // canonical half only
                        const std::array<int, 4> k{gi, gj, s, t};
                        if (mi < mj) {
                            const BlockSparseOp* A = &Lb.A.m.at(k);
                            h.mu_dots.push_back(comp_P(dpc1, ints, gi, gj, s, t));
                            const DenseMatrix* Pd = &h.mu_dots.back();
                            h.mu.push_back({A, Pd, nullptr, nullptr, 2.0, false, false});
                            h.mu.push_back({A, Pd, nullptr, nullptr, 2.0, true, false});
                        }
                        const BlockSparseOp* B = &Lb.B.m.at(k);
                        h.mu_dots.push_back(comp_Q(dpc1, ints, gi, gj, s, t));
                        const DenseMatrix* Qd = &h.mu_dots.back();
                        h.mu.push_back({B, Qd, nullptr, nullptr, 1.0, false, false});
                        if (mi < mj) h.mu.push_back({B, Qd, nullptr, nullptr, 1.0, true, false});
                    }
    }
    // env mirror: c2↔Rb internal coupling. O^R reuses Rb's STORED cre/S/A/B (disk-streamable); env is
    // dot-most-significant so the parity sits in the dot (oP·comp_S / a†·oP) ⇒ odd=false; hc=true is
    // the transpose partner. Mirrors the build_env_dotblocks fold.
    {
        const ExplicitBlock dpc2 = build_explicit_block({c2});
        const DenseMatrix oP = make_site_operators().parity.to_dense();
        for (int a = 0; a < static_cast<int>(Rb.e.orbs.size()); ++a)
            for (int s = 0; s < 2; ++s) {
                const BlockSparseOp* cre = &Rb.cre[a][s];
                h.mu_dots.push_back(matmul(oP, comp_S(dpc2, ints, Rb.e.orbs[a], s)));
                const DenseMatrix* d = &h.mu_dots.back();
                h.mu.push_back({nullptr, nullptr, d, cre, 1.0, false, false});
                h.mu.push_back({nullptr, nullptr, d, cre, 1.0, true, false});
            }
        for (int s = 0; s < 2; ++s) {
            const BlockSparseOp* S = &Rb.S.m.at({c2, s});
            h.mu_dots.push_back(matmul(dpc2.cre[0][s], oP));
            const DenseMatrix* d = &h.mu_dots.back();
            h.mu.push_back({nullptr, nullptr, d, S, 1.0, false, false});
            h.mu.push_back({nullptr, nullptr, d, S, 1.0, true, false});
        }
        // Base-only store (M2d): see the sys coupling above (×2 for A·P, hc partner for B·Q).
        for (int gi : Rb.e.orbs)
            for (int gj : Rb.e.orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = gi * 2 + s, mj = gj * 2 + t;
                        if (mi > mj) continue;  // canonical half only
                        const std::array<int, 4> k{gi, gj, s, t};
                        if (mi < mj) {
                            const BlockSparseOp* A = &Rb.A.m.at(k);
                            h.mu_dots.push_back(comp_P(dpc2, ints, gi, gj, s, t));
                            const DenseMatrix* Pd = &h.mu_dots.back();
                            h.mu.push_back({nullptr, nullptr, Pd, A, 2.0, false, false});
                            h.mu.push_back({nullptr, nullptr, Pd, A, 2.0, true, false});
                        }
                        const BlockSparseOp* B = &Rb.B.m.at(k);
                        h.mu_dots.push_back(comp_Q(dpc2, ints, gi, gj, s, t));
                        const DenseMatrix* Qd = &h.mu_dots.back();
                        h.mu.push_back({nullptr, nullptr, Qd, B, 1.0, false, false});
                        if (mi < mj) h.mu.push_back({nullptr, nullptr, Qd, B, 1.0, true, false});
                    }
    }
    // a†_i^S · S_i^E + h.c.   (i ∈ sys)
    for (int i : h.sys.orbs)
        for (int s = 0; s < 2; ++s)
            emit(h.sys.cre.at({i, s}).facs, h.env.S.at({i, s}).facs, +1.0, true, true);
    // −(S_i^S · a†_i^E + h.c.)   (i ∈ env)
    for (int i : h.env.orbs)
        for (int s = 0; s < 2; ++s)
            emit(h.sys.S.at({i, s}).facs, h.env.cre.at({i, s}).facs, -1.0, true, true);
    // 2-index family (dynamic NC/CN). NC: normal A,B on sys, complementary P,Q on env,
    // indexed by sys orbitals (k_sys² terms). CN: flip — complementary P,Q on sys, normal
    // A,B on env, indexed by env orbitals (k_env² terms). Pick the shorter block.
    // Base-only storage (KY09 §III.A): only the canonical half (μ=2·orb+spin) of A,B,P,Q is built.
    // The (q,p) partner of each ordered (p,q) term is regenerated here from the (p,q) one:
    //   A⊗P : A_qp=−A_pq AND P_qp=−P_pq ⇒ the (q,p) term ≡ the (p,q) term. Emit the canonical μ_i<μ_j
    //         once with coeff ×2 (the original summed both orderings); A_pp=P_pp=0 → no diagonal.
    //   B⊗Q : B_qp=B_pq† AND Q_qp=Q_pq† ⇒ the (q,p) term ≡ (p,q)†. Emit the canonical μ_i<μ_j with
    //         with_hc=true (the h.c. Quad IS the (q,p) term), and the diagonal μ_i=μ_j once without h.c.
    // Bit-identical to the old all-ordered-pairs emit; only the stored operator set halves. NC/CN swap
    // which side holds the normal (A,B) vs complementary (P,Q) factor.
    auto two_index = [&](const auto& Asf, const auto& Aef, const auto& Bsf, const auto& Bef,
                         const std::vector<int>& orbs) {
        for (int i : orbs)
            for (int j : orbs)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        const int mi = i * 2 + s, mj = j * 2 + t;
                        if (mi > mj) continue;  // (i,j) partner covered by the ×2 / h.c. of (j,i)
                        const std::array<int, 4> k{i, j, s, t};
                        if (mi < mj)  // A⊗P: A_pp=P_pp=0 → strict off-diagonal only, ×2 + h.c.
                            emit(Asf.at(k).facs, Aef.at(k).facs, +2.0, false, true);
                        // B⊗Q: off-diagonal with h.c. (covers (q,p)); diagonal once without h.c.
                        emit(Bsf.at(k).facs, Bef.at(k).facs, +1.0, false, mi < mj);
                    }
    };
    if (sys_normal)  // normal A,B on sys; complementary P,Q on env
        two_index(h.sys.A, h.env.P, h.sys.B, h.env.Q, h.sys.orbs);
    else             // complementary P,Q on sys; normal A,B on env
        two_index(h.sys.P, h.env.A, h.sys.Q, h.env.B, h.env.orbs);

    // op_family for the [BSMEM] d_op breakdown (consumed by make_gpu_comp_plan_bs::add_op). Tag the
    // dot-extended sys/env facs (the cross-coupling families) AND the STORED Lb/Rb operators that the
    // relocated internal-coupling Quads reference (Lb/Rb.{cre,A,B,S,P,Q,H}) — both keyed by their block
    // data ptr — so a relocated block is attributed to its true family even when uploaded before its
    // content-dedup partner. (Lb/Rb here, with scope; the map keys stay valid through plan build.)
    {
        auto tagbs = [&](const BlockSparseOp& o, signed char fam) {
            for (const DenseMatrix& m : o.blk) h.op_family[m.data().data()] = fam;
        };
        auto tagdot = [&](const DotOp& d, signed char fam) {
            for (const Fac& f : d.facs) tagbs(f.ref(), fam);  // borrow-transparent (RC1)
        };
        auto tag_sysenv = [&](const auto& X) {
            for (const auto& kv : X.cre) tagdot(kv.second, 0);
            for (const auto& kv : X.A) tagdot(kv.second, 1);
            for (const auto& kv : X.B) tagdot(kv.second, 2);
            for (const auto& kv : X.S) tagdot(kv.second, 3);
            for (const auto& kv : X.P) tagdot(kv.second, 4);
            for (const auto& kv : X.Q) tagdot(kv.second, 5);
            tagdot(X.H, 6);
        };
        tag_sysenv(h.sys);
        tag_sysenv(h.env);
        auto tag_block = [&](const RenormBlock& B) {
            for (const auto& cc : B.cre)
                for (const BlockSparseOp& o : cc) tagbs(o, 0);
            for (const auto& kv : B.A.m) tagbs(kv.second, 1);
            for (const auto& kv : B.B.m) tagbs(kv.second, 2);
            for (const auto& kv : B.S.m) tagbs(kv.second, 3);
            for (const auto& kv : B.P.m) tagbs(kv.second, 4);
            for (const auto& kv : B.Q.m) tagbs(kv.second, 5);
            tagbs(B.H, 6);
        };
        tag_block(Lb);
        tag_block(Rb);
    }
    return h;
}

// ---- Batched 1:1 complementary-operator σ kernel (build-once / apply-many) ---------------------
namespace {
// Dot-state transitions (c_in → c_out, value) of a 4×4 centre-site operator (or the
// identity if O is null). value matches applyC1/applyC2: tr=hc ⇒ O(c_in,c_out), else
// O(c_out,c_in).
void dot_transitions(const DenseMatrix* O, bool hc, std::vector<std::array<int, 2>>& io,
                     std::vector<double>& val) {
    io.clear();
    val.clear();
    if (!O) {
        for (int c = 0; c < 4; ++c) { io.push_back({c, c}); val.push_back(1.0); }
        return;
    }
    for (int cout = 0; cout < 4; ++cout)
        for (int cin = 0; cin < 4; ++cin) {
            const double v = hc ? (*O)(cin, cout) : (*O)(cout, cin);
            if (v != 0.0) { io.push_back({cin, cout}); val.push_back(v); }
        }
}
}  // namespace

void CompBatched::build(CompH&& src) {
    const bool bprof = fbprof::on();
    const double tbld0 = bprof ? fbprof::now() : 0.0;
    h = std::move(src);
    ML = h.ML;
    MR = h.MR;
    terms.clear();
    std::vector<std::array<int, 2>> io1, io2;
    std::vector<double> v1, v2;
    for (const Quad& q : h.mu) {
        dot_transitions(q.OC1, q.hc, io1, v1);
        dot_transitions(q.OC2, q.hc, io2, v2);
        for (std::size_t a = 0; a < io1.size(); ++a)
            for (std::size_t b = 0; b < io2.size(); ++b) {
                const double w = q.coeff * v1[a] * v2[b];
                if (w == 0.0) continue;
                Term t;
                t.c1 = io1[a][0]; t.c1p = io1[a][1];
                t.c2 = io2[b][0]; t.c2p = io2[b][1];
                t.w = w;
                t.OL = q.OL;   // M_L×M_L block-sparse (nullptr = identity on l)
                t.OR = q.ORr;  // M_R×M_R block-sparse (nullptr = identity on r)
                t.hc = q.hc;
                t.odd = q.odd;
                terms.push_back(t);
            }
    }
    nterm = static_cast<int>(terms.size());

    // Contiguous SZ-sector ranges of the M_L block (qn_L(l)=sys.qn[l*4]) and M_R block
    // (qn_R(r)=env.qn[r]); the block-sparse O^L/O^R blocks index into these {start,len} runs.
    auto ranges = [](const std::vector<SZ>& qn, int n, int stride) {
        std::vector<std::array<int, 2>> r;
        int i = 0;
        while (i < n) {
            int j = i + 1;
            while (j < n && qn[j * stride] == qn[i * stride]) ++j;
            r.push_back({i, j - i});
            i = j;
        }
        return r;
    };
    const std::vector<std::array<int, 2>> sysR = ranges(h.sys.qn, ML, 4);
    const std::vector<std::array<int, 2>> envR = ranges(h.env.qn, MR, 1);

    // Odd h.c. OUTPUT coupling parity (P2-V6, VRAM): the column scale (-1)^{N_L(ket)} is constant
    // per O^L KET SECTOR, i.e. constant per stage-2 GEMM operand block — so it rides as the
    // per-GEMM sign (grouped into the batched-GEMM alpha, the same mechanism as g1's input-parity
    // sgn) instead of a column-scaled COPY of every distinct odd-h.c. O^L (the old scaledOL: one
    // extra host copy AND an extra uploaded/formed d_op slot per operator, plus duplicated forming
    // recipes for the shell case). Terms keep pointing at the ORIGINAL operator; the plan build,
    // the CPU apply, the plan replayer and diagonal_bs derive the sign from (hc && odd && OL) +
    // the ket sector's particle-number parity. Only the c1'-dot part folds into the weight here.
    scaledOL.clear();  // (member retained empty — nothing references it anymore)
    {
        const double sdot[4] = {1.0, -1.0, -1.0, 1.0};  // (-1)^{N_dot(c)}
        for (int t = 0; t < nterm; ++t) {
            Term& tm = terms[t];
            if (tm.hc && tm.odd && tm.OL) tm.w *= sdot[tm.c1p];
        }
    }

    // Sort by output dot-block (c1',c2') so the per-output reduction groups are contiguous.
    std::stable_sort(terms.begin(), terms.end(), [](const Term& a, const Term& b) {
        return a.c1p * 4 + a.c2p < b.c1p * 4 + b.c2p;
    });
    if (std::getenv("DMRG_QOPS_PROF"))
        std::fprintf(stderr, "[COMPB] ML=%d MR=%d mu=%zu nterm=%d\n", ML, MR, h.mu.size(), nterm);
    if (bprof) fbprof::t_bld_terms += fbprof::now() - tbld0;  // specs (terms+scaledOL+sort) done
}

void CompBatched::set_use_gpu(bool on) {
    use_gpu_ = on;
    if (!on) { gpu_bs_.reset(); bsplan_.reset(); }
}

// Lazy per-bond device build (plan + GpuCompBs executor + fh release) — shared by apply_bs and
// the device Davidson (davidson_bs_gpu), whichever runs first.
void CompBatched::ensure_gpu_bs() const {
    const bool prof = bsprof_on();
    {
        if (!gpu_bs_) {
            gpu_res_release_buffers();  // grow done for the prev bond → free its pool so the matvec reuses VRAM
            const double tb = prof ? bsprof_now() : 0.0;
            bsplan_ = std::make_unique<GpuCompBsPlan>(make_gpu_comp_plan_bs());
            if (prof) bsprof_add(BsPhase::PlanEnum, bsprof_now() - tb);
            // RSS peak candidate: fh (h.sys/env, the dot-extended matvec ops) AND the just-built O(nterm)
            // plan descriptors (g1/g2/red) are BOTH live here — the transient the coarse per-phase sampling
            // misses (peak-RSS < VmHWM). Mark before the upload+free so [MEMTOT] can attribute it.
            if (prof) rss_mark("compb/planbuilt", -1);
            gpu_bs_ = std::make_unique<GpuCompBs>(*bsplan_, op_ctx_);  // ctor self-times CtorAlloc/CtorGroup;
                                                                        // op_ctx_ (G1) → resident sys/env ops
            if (prof) rss_mark("compb/uploaded", -1);  // + the device upload staging, still fh+plan live
            // The GpuCompBs ctor has uploaded the whole plan to the device; the heavy host
            // descriptor vectors (g1/g2/red/op_data/chunks, ~O(nterm)) are now dead weight, but
            // bsplan_ is held for the bond's Davidson iterations. pack_psi/unpack_sig only need
            // total_psi/sig + psi_blk/sig_blk → free the rest so the held host footprint is O(blocks).
            bsplan_->g1 = {}; bsplan_->g2 = {}; bsplan_->red = {};
            bsplan_->op_data = {}; bsplan_->op_size = {}; bsplan_->chunks = {};
            // fh-streaming: the OPERATOR BLOCK DATA — h.sys/h.env DotOps, the Quad/Term lists, scaledOL
            // — is the tens-of-GB per-bond fh transient, and op_data only pointed INTO it. d_op now holds
            // a device copy, and the rest of this bond (Davidson loop + decimate + grow, the RSS-peak
            // phases) never touches the host operators again: pack/unpack use only h.sysSecs/envSecs/
            // target (kept). Release it now so fh doesn't sit resident through those phases. (GPU path
            // only — the CPU apply_bs branch below still reads h.sys/env, but is not taken when use_gpu_.)
            h.sys = SysDotOps{};
            h.env = EnvDotOps{};
            h.mu = {};
            terms = {}; terms.shrink_to_fit();
            scaledOL = {}; scaledOL.shrink_to_fit();
            h.comp_forms = {};  // comp-op forming recipe + derived sources: consumed by the ctor (formed
            h.comp_src = {}; h.comp_src.shrink_to_fit();  // into d_op) → dead weight now, free with fh
            if (prof) rss_mark("compb/released", -1);  // fh + plan descriptors freed → steady-state RSS
        }
    }
}

// Device-Davidson subspace cap: DMRG_QOPS_DAV_MAXDIM (default 40, floor 8). Read once — the
// U/V budget reserve and davidson_bs_gpu must agree on the same value, and V/W now grow lazily
// toward it (gpu_davidson_ground), so lowering the knob shrinks both the reserve and the peak.
static int dav_maxdim_env() {
    static const int v = [] {
        const char* e = std::getenv("DMRG_QOPS_DAV_MAXDIM");
        const int m = e ? std::atoi(e) : 40;
        return m < 8 ? 8 : m;
    }();
    return v;
}

// Device-resident Davidson entry (P5/RC4): pack the diagonal + guess once, run the whole Krylov
// loop on the GPU (gpu_davidson_ground), unpack the converged vector. Returns NaN when the device
// path is unavailable (no GPU mode, kill switch, VRAM too tight, any CUDA error) — the caller
// falls back to the host davidson_ground_bs.
double CompBatched::davidson_bs_gpu(const DotBlockVec& diag, DotBlockVec& psi, int max_it) const {
    if (!use_gpu_ || std::getenv("DMRG_QOPS_HOST_DAVIDSON"))
        return std::numeric_limits<double>::quiet_NaN();
    try {
        ensure_gpu_bs();
        const int n = bsplan_->total_psi;
        if (n <= 0 || bsplan_->total_sig != n) return std::numeric_limits<double>::quiet_NaN();
        std::vector<double> pdiag = pack_psi(*bsplan_, diag);
        std::vector<double> ppsi = pack_psi(*bsplan_, psi);
        const double e = gpu_davidson_ground(*gpu_bs_, n, pdiag.data(), ppsi.data(), max_it,
                                             dav_maxdim_env(), /*rtol=*/1e-7);
        psi = unpack_sig(*bsplan_, ppsi);
        return e;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[davidson-gpu] host fallback: %s\n", ex.what());
        return std::numeric_limits<double>::quiet_NaN();
    }
}

DotBlockVec CompBatched::apply_bs(const DotBlockVec& psi) const {
    if (use_gpu_) {  // block-sparse device executor (plan + GpuCompBs built once per bond)
        const bool prof = bsprof_on();
        ensure_gpu_bs();
        const double t0 = prof ? bsprof_now() : 0.0;
        std::vector<double> ppsi = pack_psi(*bsplan_, psi);
        std::vector<double> psig(bsplan_->total_sig, 0.0);
        if (prof) bsprof_add(BsPhase::Pack, bsprof_now() - t0);
        gpu_bs_->apply(ppsi.data(), psig.data());  // H2D / Gemm / Kern / D2H timed inside
        const double t2 = prof ? bsprof_now() : 0.0;
        DotBlockVec out = unpack_sig(*bsplan_, psig);
        if (prof) bsprof_add(BsPhase::Unpack, bsprof_now() - t2);
        return out;
    }
    const std::vector<SecRange>& Ls = h.sysSecs;  // L-block sectors (O^L bra/ket index)
    const std::vector<SecRange>& Rs = h.envSecs;  // R-block sectors (O^R bra/ket index)
    std::map<int, int> lOf, rOf;                  // start offset → sector index
    for (int i = 0; i < static_cast<int>(Ls.size()); ++i) lOf[Ls[i].start] = i;
    for (int j = 0; j < static_cast<int>(Rs.size()); ++j) rOf[Rs[j].start] = j;

    // Input lookup per dot pair: in[c1*4+c2][(l-sec, r-sec)] → block.
    std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> in;
    for (int cc = 0; cc < 16; ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) {
            // Skip blocks whose sectors are not in this bond's basis: a stale cross-sweep guess
            // lives in a different (re-grown) basis — those blocks just don't contribute (the dense
            // path likewise tolerates a stale guess; Davidson refines it).
            const auto li = lOf.find(bk.r0), ri = rOf.find(bk.c0);
            if (li != lOf.end() && ri != rOf.end()) in[cc][{li->second, ri->second}] = &bk.m;
        }

    using BMap = std::map<std::pair<int, int>, DenseMatrix>;
    auto acc = [](BMap& M, std::pair<int, int> key, const DenseMatrix& P) {
        auto it = M.find(key);
        if (it == M.end()) { M.emplace(key, P); return; }
        auto& d = it->second.data();
        const auto& s = P.data();
        for (std::size_t e = 0; e < d.size(); ++e) d[e] += s[e];
    };
    auto scaled = [](const DenseMatrix& A, double s) {
        if (s == 1.0) return A;
        DenseMatrix B = A;
        for (double& x : B.data()) x *= s;
        return B;
    };
    const int kN[4] = {0, 1, 1, 2};  // N_dot(c)
    const SZ kdot[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};  // dot-state QN
    std::array<BMap, 16> out;

    for (int t = 0; t < nterm; ++t) {
        const Term& tm = terms[t];
        const int cc = tm.c1 * 4 + tm.c2, ccp = tm.c1p * 4 + tm.c2p;
        const bool negIn = tm.odd && !tm.hc;  // input sys-coupling parity (else folded into O^L/w)

        // stage 1: U(l-sec, r'-sec) = op(O^R) on input(l-sec, r-sec), with the input parity sign.
        BMap U;
        for (const auto& [key, mp] : in[cc]) {
            const int li = key.first, rj = key.second;
            const double sgn = (negIn && ((Ls[li].q.n + kN[tm.c1]) & 1)) ? -1.0 : 1.0;
            if (!tm.OR) { acc(U, {li, rj}, scaled(*mp, sgn)); continue; }
            const BlockSparseOp& O = *tm.OR;
            for (int o = 0; o < O.nblocks(); ++o) {
                if (!tm.hc && O.ket[o] == rj)  // op = O^Rᵀ : out r' = bra, contract ket
                    acc(U, {li, O.bra[o]}, scaled(matmul(*mp, transpose(O.blk[o])), sgn));
                else if (tm.hc && O.bra[o] == rj)  // op = O^R : out r' = ket, contract bra
                    acc(U, {li, O.ket[o]}, scaled(matmul(*mp, O.blk[o]), sgn));
            }
        }
        // stage 2: V(l'-sec, r'-sec) = op(O^L) on U(l-sec, r'-sec). sOL (P2-V6): the odd-h.c.
        // column parity (-1)^{N_L(ket)} — formerly a scaledOL operator copy — applied per block.
        const bool sOL = tm.hc && tm.odd && tm.OL;
        BMap V;
        for (const auto& [key, Um] : U) {
            const int li = key.first, rj = key.second;
            if (!tm.OL) { acc(V, {li, rj}, Um); continue; }
            const BlockSparseOp& O = *tm.OL;
            for (int o = 0; o < O.nblocks(); ++o) {
                if (!tm.hc && O.ket[o] == li)  // op = O^L : out l' = bra, contract ket
                    acc(V, {O.bra[o], rj}, matmul(O.blk[o], Um));
                else if (tm.hc && O.bra[o] == li) {  // op = O^Lᵀ : out l' = ket, contract bra
                    const double s2 = (sOL && (Ls[O.ket[o]].q.n & 1)) ? -1.0 : 1.0;
                    acc(V, {O.ket[o], rj}, scaled(matmul(transpose(O.blk[o]), Um), s2));
                }
            }
        }
        // reduction (Eq. 13): σ(c1',c2')(l'-sec, r'-sec) += ζ_t · V.
        for (const auto& [key, Vm] : V) acc(out[ccp], key, scaled(Vm, tm.w));
    }

    // Emit the CANONICAL target-sector structure (all allowed (l-sec, r-sec) blocks per output dot
    // pair, zero where no term contributed) — identical block list to DotBlockVec::from_dense, so
    // every vector in the target sector shares one structure (Davidson dot/axpy align by index).
    DotBlockVec sig;
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const int cc = c1 * 4 + c2;
            const SZ tcc = h.target - kdot[c1] - kdot[c2];
            BMap& M = out[cc];
            for (int li = 0; li < static_cast<int>(Ls.size()); ++li)
                for (int rj = 0; rj < static_cast<int>(Rs.size()); ++rj) {
                    if (Ls[li].q + Rs[rj].q != tcc) continue;
                    auto it = M.find({li, rj});
                    if (it != M.end())
                        sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, std::move(it->second)});
                    else
                        sig.blk[cc].blocks.push_back(
                            {Ls[li].start, Rs[rj].start, DenseMatrix(Ls[li].len, Rs[rj].len, 0.0)});
                }
        }
    return sig;
}

GpuCompBsPlan CompBatched::make_gpu_comp_plan_bs() const {
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;
    const int kN[4] = {0, 1, 1, 2};
    const SZ kdot[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
    GpuCompBsPlan p;
    p.ML = ML;
    p.MR = MR;
    p.nterm = nterm;

    // Global operator-block dedup (called in the sequential merge below). The facs feeding the matvec
    // store their block data as separate COPIES, so distinct fac.block pointers often hold byte-identical
    // operators — a pointer-only dedup uploads each copy to d_op. So dedup by CONTENT too: hash the block
    // doubles, and on a hash hit verify with a full memcmp before reusing (no false merge → bit-identical).
    // d_op then holds each distinct operator once (complementary-operator stores its qops once). N2/6-31g BD=200: ~1.29×.
    std::unordered_map<const double*, int> opidx;             // ptr → id (fast path for repeat pointers)
    std::unordered_map<std::uint64_t, std::vector<int>> ophash;  // content hash → candidate ids
    auto chash = [](const double* d, int n) -> std::uint64_t {
        // FNV-1a over ~64 evenly-spaced doubles + the size — NOT the whole block. The full-block scan was
        // O(block) and dominated the sequential merge (A100 M=1500: [PLANPROF] phase2a=58s, 2b=0). A hash
        // COLLISION is still fully verified by the memcmp below (bit-identical dedup preserved); the
        // sampling only risks a few extra memcmps (rare — distinct operator blocks almost always differ in
        // the 64-point sample), trading O(block) hashing for O(1). Small blocks (n<64) still hash in full.
        std::uint64_t h = 1469598103934665603ull ^ static_cast<std::uint64_t>(n);
        const auto* u = reinterpret_cast<const std::uint64_t*>(d);
        const int S = n < 64 ? n : 64;
        for (int i = 0; i < S; ++i) {
            const int idx = static_cast<int>(static_cast<long>(i) * n / S);
            h = (h ^ u[idx]) * 1099511628211ull;
        }
        return h;
    };
    // Block-data-ptr → operator family (0=a 1=A 2=B 3=S 4=P 5=Q 6=H) for the [BSMEM] breakdown.
    // Precomputed in build_comp over the dot-extended sys/env facs AND the relocated-coupling Lb/Rb
    // stored ops (which this method cannot see) — so add_op attributes a relocated block to its true
    // family even when uploaded before its content-dedup partner. See CompH::op_family.
    const std::unordered_map<const double*, signed char>& op_family = h.op_family;
    auto add_op = [&](const double* ptr, int size) -> int {
        auto it = opidx.find(ptr);
        if (it != opidx.end()) return it->second;
        // A comp-op OUTPUT block (in comp_forms) gets its value from its forming recipe, keyed by THIS ptr —
        // it must NEVER content-dedup (in either direction). Otherwise, when the facs are built as zero shells
        // (comp_shell), all same-dim comp-op blocks are byte-identical (all zeros) and would collapse to one
        // slot, so only one recipe would fire and every other formed fac would read the wrong value. (Ptr-
        // dedup above stays valid: the same block referenced twice is the same slot.)
        // FAST PATH (checked BEFORE hashing): a formed block never joins a dedup bucket, so do not
        // chash/memcmp its host data at all — the shells are large zero fills, and hashing them was
        // pure waste (they are formed on the device, their host bytes are never meaningful).
        // Same for CTX-RESIDENT blocks (G1 A/B stash today; ctx-resident block-P/Q next): their
        // device copy is referenced by ptr in the ctor, so (a) content-dedup onto another block
        // would DROP the ptr from op_data and forfeit the resident reference, and (b) a future
        // diag-shell's host bytes are shorter than op_size — the memcmp would read out of bounds.
        if (h.comp_forms.count(ptr) != 0 || (op_ctx_ && op_ctx_->has(ptr))) {
            const int id = static_cast<int>(p.op_data.size());
            p.op_data.push_back(ptr);
            p.op_size.push_back(size);
            auto ff = op_family.find(ptr);
            if (ff != op_family.end()) p.op_fam[ff->second] += size;
            opidx.emplace(ptr, id);
            return id;  // intentionally NOT in any hash bucket (never a dedup candidate)
        }
        std::vector<int>& bucket = ophash[chash(ptr, size)];
        for (int cand : bucket)
            if (h.comp_forms.count(p.op_data[cand]) == 0 && p.op_size[cand] == size &&
                std::memcmp(p.op_data[cand], ptr, static_cast<std::size_t>(size) * sizeof(double)) == 0) {
                opidx.emplace(ptr, cand);  // byte-identical to an already-uploaded op → reuse it
                return cand;
            }
        const int id = static_cast<int>(p.op_data.size());
        p.op_data.push_back(ptr);
        p.op_size.push_back(size);
        auto ff = op_family.find(ptr);  // attribute this distinct block to its family
        if (ff != op_family.end()) p.op_fam[ff->second] += size;
        opidx.emplace(ptr, id);
        bucket.push_back(id);
        return id;
    };

    // Canonical Ψ/σ layout (DotBlockVec emit order): cc=c1*4+c2, then (li,rj) with allowed QN.
    // coffArr[(cc·nL+li)·nR+rj] = packed offset (−1 if not allowed) for the reduction lookup;
    // cohort[cc] = the canonical input blocks of dot pair cc, so stage 1 iterates ~S blocks per
    // term instead of nL·nR (the dominant PlanEnum cost at large nterm).
    const int nL = static_cast<int>(Ls.size()), nR = static_cast<int>(Rs.size());
    std::vector<int> coffArr(16 * nL * nR, -1);
    struct Cb { int li, rj, off; };
    std::array<std::vector<Cb>, 16> cohort;
    int off = 0;
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const int cc = c1 * 4 + c2;
            const SZ tcc = h.target - kdot[c1] - kdot[c2];
            for (int li = 0; li < nL; ++li)
                for (int rj = 0; rj < nR; ++rj) {
                    if (Ls[li].q + Rs[rj].q != tcc) continue;
                    coffArr[(cc * nL + li) * nR + rj] = off;
                    cohort[cc].push_back({li, rj, off});
                    p.psi_blk.push_back({off, Ls[li].len, Rs[rj].len});
                    p.sig_blk.push_back({off, Ls[li].len, Rs[rj].len});
                    off += Ls[li].len * Rs[rj].len;
                }
        }
    p.total_psi = p.total_sig = off;

    // Per-term enumeration is independent (each term owns a contiguous U/V range), so it parallelizes:
    // PHASE 1 (OpenMP) builds each term's g1/g2/red with U/V offsets LOCAL to the term, per-term color
    // counting, and a per-term operator dedup (op blocks recorded as local indices). PHASE 2
    // (sequential, cheap) prefix-sums the U/V bases, remaps the local op indices to the global op
    // table, and appends in term order — producing a plan equivalent to the serial build.
    struct TP {
        std::vector<GpuCompBsPlan::G1> g1;
        std::vector<GpuCompBsPlan::G2> g2;
        std::vector<GpuCompBsPlan::Red> red;
        std::vector<const double*> ops;  // per-term op blocks; g1.b_op/g2.a_op index into this
        std::vector<int> opsz;
        int uloc = 0, vloc = 0;
    };
    // Cap each chunk's U (and V) intermediate at a doubles budget so the REUSED U/V device buffers
    // stay bounded (VRAM ~ budget, independent of nterm — this is the GPU-scaling fix). A term larger
    // than the budget forms its own chunk. A flat per-term layout (no chunking) would make U/V grow
    // as nterm·M²/S — the VRAM blow-up this avoids.
    //
    // Budget selection (priority): (1) DMRG_COMP_GPU_CHUNK (doubles) if set — explicit, deterministic,
    // the right choice for MPI/HPC runs with a known device topology; (2) else the ADAPTIVE default —
    // reserve d_op + ψ/σ out of free VRAM and split the rest between U/V, so the buffers fill the card
    // WITHOUT crowding out d_op (the fixed 16M left big GPUs idle and forced needless chunking; the old
    // greedy ~50%-of-free tipped mid-M bonds into slow managed memory). (3) Fixed 16M floor when no
    // device / cudaMemGetInfo fails (CPU-replay, no-CUDA build, tests).
    // Distinct-operator storage split into UPLOADED stored blocks vs FORMED comp-ops (velems:
    // compact shells occupy their FULL block, on whichever side they live). Feeds both the
    // resident-vs-rolling forming decision and the adaptive U/V reserve below.
    std::size_t up_doubles = 0, formed_doubles = 0;
    {
        std::unordered_map<const BlockSparseOp*, char> seen;
        auto formed_op = [&](const BlockSparseOp* O) {
            return O->nblocks() && h.comp_forms.count(O->blk[0].data().data()) != 0;
        };
        for (const Term& tm : terms) {
            if (tm.OR && seen.emplace(tm.OR, 0).second)
                (formed_op(tm.OR) ? formed_doubles : up_doubles) += tm.OR->velems();
            if (tm.OL && seen.emplace(tm.OL, 0).second)
                (formed_op(tm.OL) ? formed_doubles : up_doubles) += tm.OL->velems();
        }
    }
    // P5 reserve: the device Davidson holds V/W (2 × maxdim × n) NEXT to d_op + U/V. Without
    // this the adaptive budget hands all remaining VRAM to U/V and gpu_davidson_ground falls
    // back to the host at exactly the most expensive mid-chain bonds (measured @M=3000: two
    // "VRAM too tight" fallbacks with U/V at 16.4 GB while V/W needed 14 GB).
    const std::size_t dav_reserve =
        (use_gpu_ && !std::getenv("DMRG_QOPS_HOST_DAVIDSON"))
            ? 2ul * static_cast<std::size_t>(dav_maxdim_env()) *
                  static_cast<std::size_t>(p.total_psi)  // V/W columns (davidson_bs_gpu)
            : 0;
    // M3a': RESIDENT vs ROLLING forming. The rolling window bounds VRAM but RE-FORMS every
    // apply — kern-dominated at small/mid M (measured @M=1500: matvec.kern 64 → 1473 s while
    // VRAM sat at 20/64 GB). So keep the formed set RESIDENT (one forming pass per bond, in
    // the ctor) whenever it fits the card next to everything else, and roll ONLY when
    // residency would not fit — that is exactly where the window buys bond dimension.
    // DMRG_COMP_FORM_RESIDENT=1/0 forces either mode.
    long fb = 128L << 20;  // rolling window budget (doubles); DMRG_COMP_FORM_CHUNK overrides
    if (const char* e = std::getenv("DMRG_COMP_FORM_CHUNK")) {
        const long v = std::atol(e);
        if (v > 0) fb = v;
    }
    bool form_res = true;
    if (!h.comp_forms.empty()) {
        const std::size_t cf = gpu_bs_clean_free_bytes();
        const std::size_t fixed_b =
            (up_doubles + formed_doubles + dav_reserve + static_cast<std::size_t>(p.total_psi) +
             p.total_sig + 2ul * (16u << 20)) *
            sizeof(double);
        form_res = cf == 0 || fixed_b + cf / 8 <= cf;  // 12.5% margin; no device info → resident
        if (const char* e = std::getenv("DMRG_COMP_FORM_RESIDENT")) form_res = std::atoi(e) != 0;
    }
    p.form_resident = form_res;
    long budget = 16L << 20;
    if (chunk_budget_ > 0) {
        budget = chunk_budget_;  // (1) explicit override from the caller (Python set_chunk_budget)
    } else if (const char* e = std::getenv("DMRG_COMP_GPU_CHUNK")) {
        const long v = std::atol(e);
        if (v > 0) budget = v;  // (2) environment override (legacy / tests)
    } else {
        // (3) adaptive default. Reserve what the ctor will put on the device — the uploaded
        // stored blocks + (resident formed set | rolling window) — so U/V fills the REST of
        // the card without crowding d_op; the ctor makes the final plain-vs-managed call.
        const std::size_t op_doubles =
            up_doubles + (form_res ? formed_doubles : static_cast<std::size_t>(fb));
        // Reserve the LARGER of this bond's d_op and the grow-only d_op pool slot (the running max over
        // bonds/sweeps): the slot holds the biggest d_op, so the U/V budget must leave room for THAT,
        // not just this bond — else a small-d_op bond hands out big U/V that, with the retained big d_op
        // slot, overruns VRAM. Paired with the shrink-fit U/V slots, this keeps d_op_max + U + V ≤ VRAM
        // at every bond as d_op grows over the sweeps (the reserve must track the retained MAX d_op
        // slot, else a later high-d_op bond overruns the device).
        const std::size_t op_reserve = std::max(op_doubles, gpu_bs_dop_slot_doubles());
        const std::size_t reserve =
            op_reserve + dav_reserve + static_cast<std::size_t>(p.total_psi) + p.total_sig;
        const std::size_t adaptive = gpu_adaptive_uv_budget_doubles(reserve);
        if (adaptive > 16UL << 20) budget = static_cast<long>(adaptive);  // only ever RAISE above the floor
    }
    // Clamp the per-chunk U/V budget so one chunk's buffer stays below INT_MAX doubles: uoff/voff,
    // total_U/total_V, and the GPU g1/g2 u_off/v_off descriptors are all 32-bit. base-only shrank d_op,
    // which let the reserve-aware adaptive budget grow past 2^31 doubles (~17 GB) at full-M bonds; uoff
    // then wrapped negative, the chunk never closed, total_U collapsed to ~0 (the "U/V=0MB" in the log)
    // and the matvec GEMMs wrote out of bounds. Cap at
    // 1<<30 doubles (8.6 GB/buffer): more than any bond needs, bounds U/V VRAM (more room for d_op),
    // int-safe. Full 64-bit offsets — needed once op_tot itself exceeds INT_MAX (~BD 2800 base-only) —
    // are a separate backlog item. Applies to all three budget sources (caller / env / adaptive).
    constexpr long kMaxChunkDoubles = 1L << 30;
    if (budget > kMaxChunkDoubles) budget = kMaxChunkDoubles;
    // M3a rolling-forming window budget: a chunk also closes when the formed comp-op blocks it
    // references would exceed this (rolling mode only — resident mode never closes on forming
    // and builds no window). See the resident-vs-rolling decision above.
    const long form_budget = form_res ? std::numeric_limits<long>::max() : fb;
    const bool track_window = !form_res && !h.comp_forms.empty();
    int uoff = 0, voff = 0, g1lo = 0, g2lo = 0, redlo = 0;
    // Running g1/g2/red totals (== p.g1.size() etc. AT batch boundaries). PHASE-2b writes each term's
    // entries at a PRE-COMPUTED offset, so PHASE-2a must track the running totals itself — p.g1 is only
    // grown to g1cnt AFTER 2a computes the batch's offsets — rather than reading the not-yet-grown p.g1.size().
    long g1cnt = 0, g2cnt = 0, redcnt = 0;
    // Per-chunk formed-window state (M3a): ptr-keyed dedup + (global op id, window offset) pairs.
    long cw = 0;
    std::unordered_set<const double*> cseen;
    std::vector<int> cw_op;
    std::vector<long> cw_off;
    auto close_chunk = [&] {
        GpuCompBsPlan::Chunk ck{g1lo, static_cast<int>(g1cnt), g2lo, static_cast<int>(g2cnt),
                                redlo, static_cast<int>(redcnt)};
        ck.win_doubles = cw;
        ck.w_lo = static_cast<int>(p.cwin_op.size());
        p.cwin_op.insert(p.cwin_op.end(), cw_op.begin(), cw_op.end());
        p.cwin_off.insert(p.cwin_off.end(), cw_off.begin(), cw_off.end());
        ck.w_hi = static_cast<int>(p.cwin_op.size());
        p.chunks.push_back(ck);
        p.window_doubles = std::max(p.window_doubles, cw);
        g1lo = static_cast<int>(g1cnt);
        g2lo = static_cast<int>(g2cnt);
        redlo = static_cast<int>(redcnt);
        p.total_U = std::max(p.total_U, uoff);
        p.total_V = std::max(p.total_V, voff);
        uoff = voff = 0;
        cw = 0;
        cseen.clear();
        cw_op.clear();
        cw_off.clear();
    };
    // Build the per-term descriptors (TP) in BATCHES rather than all nterm at once: the full tps[]
    // is the largest host transient (O(nterm), ~350 MB at M=40/6-31G) and in the merge it coexists
    // with the persistent p.g1/g2/red — so the build peak was ~tps + plan. Building BATCH terms,
    // merging+freeing them, then the next batch bounds the tps transient to O(BATCH) while leaving
    // the plan (and its chunk layout) byte-identical to the all-at-once build. Each batch is built
    // in parallel (BATCH ≫ threads), the merge is sequential (chunk/op-dedup state carries across
    // batches). The estimate-from-first-batch reserve avoids p.g1/g2/red realloc copy-transients
    // (a realloc near the final ~200 MB would itself spike ~3×, negating the batching win).
    int BATCH = 32768;  // terms per build batch
    if (plan_batch_ > 0) BATCH = plan_batch_;  // explicit override from the caller (set_plan_batch)
    else if (const char* e = std::getenv("DMRG_COMP_PLAN_BATCH")) {  // env override (tests use a tiny
        const int v = std::atoi(e);                                   // value to force the multi-batch
        if (v > 0) BATCH = v;                                         // path on a small bond)
    }
    const bool dbg_plan = std::getenv("DMRG_QOPS_DEBUG") != nullptr;
    std::size_t tps_peak_b = 0;  // peak single-batch tps bytes (the actual transient now)
    bool reserved = false;
    // planEnum sub-split ([PLANPROF] when profiling): phase1 = the parallel per-term TP build; phase2 =
    // the SEQUENTIAL merge (prefix-sum U/V, global op-dedup, append the ~tens-of-millions g1/g2/red); the
    // Stage-3 comp-op forming recipe is timed separately below. Localizes WHICH part of the 90s planEnum
    // is the target — parallel work that wants more cores vs the sequential append that does not scale.
    const bool pprof = bsprof_on();
    double t_p1 = 0, t_p2a = 0, t_p2b = 0;  // phase2 split: 2a = sequential (chunk/dedup/offsets), 2b = parallel write
    for (int t0 = 0; t0 < nterm; t0 += BATCH) {
        const int t1 = std::min(t0 + BATCH, nterm);
        std::vector<TP> tps(t1 - t0);
        const double _tp1 = pprof ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, 16)
        for (int t = t0; t < t1; ++t) {
            TP& tp = tps[t - t0];
            const Term& tm = terms[t];
            const int cc = tm.c1 * 4 + tm.c2, ccp = tm.c1p * 4 + tm.c2p;
            const bool negIn = tm.odd && !tm.hc;
            std::unordered_map<const double*, int> lop;  // per-term op dedup → local index
            // Registers (ptr, VIRTUAL size): for a compact shell (P2-S3) the d_op slot must be the
            // full brows×bcols block (the GPU forms the values there); the host holds only the diag.
            auto ladd = [&](const BlockSparseOp& O, int o) -> int {
                const double* ptr = O.blk[o].data().data();
                auto it = lop.find(ptr);
                if (it != lop.end()) return it->second;
                const int id = static_cast<int>(tp.ops.size());
                tp.ops.push_back(ptr);
                tp.opsz.push_back(O.brows(o) * O.bcols(o));
                lop.emplace(ptr, id);
                return id;
            };
            std::map<std::pair<int, int>, int> uslot, vslot;
            std::map<int, int> colorU, colorV;
            auto getU = [&](int li, int rj2, int rows, int cols) {
                auto it = uslot.find({li, rj2});
                if (it != uslot.end()) return it->second;
                const int o = tp.uloc; uslot[{li, rj2}] = o; tp.uloc += rows * cols; return o;
            };
            auto getV = [&](int li2, int rj2, int rows, int cols) {
                auto it = vslot.find({li2, rj2});
                if (it != vslot.end()) return it->second;
                const int o = tp.vloc; vslot[{li2, rj2}] = o; tp.vloc += rows * cols; return o;
            };
            // Stage 1: U(li, r'-sec) = sgn · Ψ(li,rj) · op(O^R).
            for (const Cb& cb : cohort[cc]) {
                const int li = cb.li, rj = cb.rj, a_off = cb.off, Ll = Ls[li].len, Rrj = Rs[rj].len;
                const double sgn = (negIn && ((Ls[li].q.n + kN[tm.c1]) & 1)) ? -1.0 : 1.0;
                if (!tm.OR) {
                    const int u = getU(li, rj, Ll, Rrj);
                    tp.g1.push_back({colorU[u]++, Ll, Rrj, Rrj, a_off, Rrj, sgn, -1, 0, false, u});
                    continue;
                }
                const BlockSparseOp& O = *tm.OR;
                for (int o = 0; o < O.nblocks(); ++o) {
                    if (!tm.hc && O.ket[o] == rj) {
                        const int rpr = O.bra[o], Rb = Rs[rpr].len, u = getU(li, rpr, Ll, Rb);
                        tp.g1.push_back({colorU[u]++, Ll, Rb, Rrj, a_off, Rrj, sgn, ladd(O, o),
                                         O.bcols(o), true, u});
                    } else if (tm.hc && O.bra[o] == rj) {
                        const int rpr = O.ket[o], Rk = Rs[rpr].len, u = getU(li, rpr, Ll, Rk);
                        tp.g1.push_back({colorU[u]++, Ll, Rk, Rrj, a_off, Rrj, sgn, ladd(O, o),
                                         O.bcols(o), false, u});
                    }
                }
            }
            // Stage 2: V(l'-sec, r'-sec) = op(O^L) · U. sOL (P2-V6): the odd-h.c. column parity
            // (-1)^{N_L(ket)} — constant per operand block — rides as the per-GEMM sign instead
            // of the former column-scaled scaledOL copy.
            const bool sOL = tm.hc && tm.odd && tm.OL;
            for (const auto& [key, u] : uslot) {
                const int li = key.first, rj2 = key.second, Lli = Ls[li].len, Rc = Rs[rj2].len;
                if (!tm.OL) {
                    const int v = getV(li, rj2, Lli, Rc);
                    tp.g2.push_back({colorV[v]++, Lli, Rc, Lli, -1, 0, false, u, v});
                    continue;
                }
                const BlockSparseOp& O = *tm.OL;
                for (int o = 0; o < O.nblocks(); ++o) {
                    if (!tm.hc && O.ket[o] == li) {
                        const int lpr = O.bra[o], Lb = Ls[lpr].len, v = getV(lpr, rj2, Lb, Rc);
                        tp.g2.push_back({colorV[v]++, Lb, Rc, Lli, ladd(O, o), O.bcols(o), false, u, v});
                    } else if (tm.hc && O.bra[o] == li) {
                        const int lpr = O.ket[o], Lk = Ls[lpr].len, v = getV(lpr, rj2, Lk, Rc);
                        const double s2 = (sOL && (Ls[O.ket[o]].q.n & 1)) ? -1.0 : 1.0;
                        tp.g2.push_back({colorV[v]++, Lk, Rc, Lli, ladd(O, o), O.bcols(o), true, u, v, s2});
                    }
                }
            }
            // Reduction: σ[ccp](l'-sec, r'-sec) += ζ_t · V.
            for (const auto& [key, v] : vslot) {
                const int so = coffArr[(ccp * nL + key.first) * nR + key.second];
                if (so < 0) continue;
                tp.red.push_back({v, so, Ls[key.first].len, Rs[key.second].len, tm.w});
            }
        }
        if (pprof) t_p1 += bsprof_now() - _tp1;
        // Reserve p.g1/g2/red once, extrapolating from this first batch (+20% headroom).
        if (!reserved) {
            std::size_t b1 = 0, b2 = 0, br = 0;
            for (const TP& tp : tps) { b1 += tp.g1.size(); b2 += tp.g2.size(); br += tp.red.size(); }
            const double scale = 1.2 * static_cast<double>(nterm) / static_cast<double>(t1 - t0);
            p.g1.reserve(static_cast<std::size_t>(b1 * scale));
            p.g2.reserve(static_cast<std::size_t>(b2 * scale));
            p.red.reserve(static_cast<std::size_t>(br * scale));
            reserved = true;
        }
        // PHASE 2 (this batch): 2a (sequential) computes each term's chunk placement, U/V bases, the
        // global op-index remap (gmap) and its global g1/g2/red write offsets — cheap O(nterm)/O(ops)
        // scans that carry state across terms (chunk boundaries + the shared op-dedup table). 2b (parallel)
        // then WRITES each term's remapped entries into disjoint p.g1/g2/red ranges — the tens-of-millions-
        // entry copy that dominated the old serial merge (A100 M=1500: 61s of the ~86s planEnum). The plan
        // is byte-identical to the serial append: same term order, same chunk boundaries, same op indices.
        const double _tp2a = pprof ? bsprof_now() : 0.0;
        const int nb = t1 - t0;
        std::vector<int> baseU(nb), baseV(nb);
        std::vector<long> o1(nb), o2(nb), orr(nb), gmoff(nb);  // per-term global write offsets + gmap slice
        std::vector<int> gflat;  // flattened per-term local→global op maps (avoids nb small allocations)
        for (int t = t0; t < t1; ++t) {
            const int k = t - t0;
            TP& tp = tps[k];
            // M3a: this term's NEW formed-window bytes (formed blocks not yet in the chunk window).
            long newf = 0;
            if (track_window)
                for (std::size_t i = 0; i < tp.ops.size(); ++i)
                    if (!cseen.count(tp.ops[i]) && h.comp_forms.count(tp.ops[i]))
                        newf += tp.opsz[i];
            if (uoff > 0 && (uoff + tp.uloc > budget || voff + tp.vloc > budget ||
                             cw + newf > form_budget))
                close_chunk();
            baseU[k] = uoff;
            baseV[k] = voff;
            uoff += tp.uloc;
            voff += tp.vloc;
            gmoff[k] = static_cast<long>(gflat.size());
            for (std::size_t i = 0; i < tp.ops.size(); ++i) {
                const int gid = add_op(tp.ops[i], tp.opsz[i]);
                gflat.push_back(gid);
                // Register formed blocks in the chunk window (first use in this chunk assigns the offset).
                if (track_window && h.comp_forms.count(tp.ops[i]) &&
                    cseen.insert(tp.ops[i]).second) {
                    cw_op.push_back(gid);
                    cw_off.push_back(cw);
                    cw += tp.opsz[i];
                }
            }
            o1[k] = g1cnt;
            o2[k] = g2cnt;
            orr[k] = redcnt;
            g1cnt += static_cast<long>(tp.g1.size());
            g2cnt += static_cast<long>(tp.g2.size());
            redcnt += static_cast<long>(tp.red.size());
        }
        if (pprof) t_p2a += bsprof_now() - _tp2a;  // 2a done (sequential: chunk/op-dedup/offsets)
        // Grow the plan vectors to this batch's running totals (the reserve above avoids a realloc here),
        // then fill in parallel. resize default-constructs the new slots — every one is overwritten in 2b.
        p.g1.resize(g1cnt);
        p.g2.resize(g2cnt);
        p.red.resize(redcnt);
        const double _tp2b = pprof ? bsprof_now() : 0.0;
#pragma omp parallel for schedule(dynamic, 16)
        for (int t = t0; t < t1; ++t) {
            const int k = t - t0;
            TP& tp = tps[k];
            const int bU = baseU[k], bV = baseV[k];
            const int* gm = gflat.data() + gmoff[k];
            long w = o1[k];
            for (GpuCompBsPlan::G1 e : tp.g1) {
                e.u_off += bU;  // chunk-local
                if (e.b_op >= 0) e.b_op = gm[e.b_op];
                p.g1[w++] = e;
            }
            w = o2[k];
            for (GpuCompBsPlan::G2 e : tp.g2) {
                e.b_off += bU;  // chunk-local
                e.v_off += bV;  // chunk-local
                if (e.a_op >= 0) e.a_op = gm[e.a_op];
                p.g2[w++] = e;
            }
            w = orr[k];
            for (GpuCompBsPlan::Red e : tp.red) {
                e.v_off += bV;  // chunk-local V; e.s_off stays global (σ accumulates across chunks)
                p.red[w++] = e;
            }
        }
        if (pprof) t_p2b += bsprof_now() - _tp2b;  // 2b done (parallel write)
        if (dbg_plan) {
            std::size_t b = 0;
            for (const TP& tp : tps)
                b += tp.g1.size() * sizeof(GpuCompBsPlan::G1) + tp.g2.size() * sizeof(GpuCompBsPlan::G2)
                   + tp.red.size() * sizeof(GpuCompBsPlan::Red)
                   + tp.ops.size() * (sizeof(const double*) + sizeof(int));
            tps_peak_b = std::max(tps_peak_b, b);
        }
    }
    if (uoff > 0) close_chunk();  // final partial chunk
    const double _ts3 = pprof ? bsprof_now() : 0.0;

    // Stage 3 (device-resident comp-ops): op_data blocks that are complementary-operator OUTPUTS (in
    // h.comp_forms) are marked FORMED (GpuCompBs builds them IN d_op from the stored ops) instead of
    // uploaded. Each forming input goes through add_op, so inputs that are ALREADY matvec operators
    // (X.A/B) dedup (no re-upload) — only the comp-op-specific inputs are added, and the comp-op OUTPUT
    // upload is replaced by a device reduction. add_op appends; op_formed grows with the sources (=0).
    if (!h.comp_forms.empty()) {
        const int n0 = static_cast<int>(p.op_data.size());
        p.op_formed.assign(n0, 0);
        // Pass A: mark EVERY comp-op output block formed FIRST — so a forming source can never dedup onto
        // a formed block (that would make the forming read a block being formed in the same kernel launch).
        for (int i = 0; i < n0; ++i)
            if (h.comp_forms.count(p.op_data[i])) p.op_formed[i] = 1;
        // add_src: like add_op but NEVER resolves a forming input to a FORMED block — the forming must read
        // uploaded data, not a block being written in the same forming pass. A source can alias a formed
        // block via EITHER dedup: content (same bytes) OR ptr (the source is also a matvec operator that
        // content-deduped onto a comp-op output during the plan build, so opidx[src] → the formed id). Both
        // are skipped; src_up caches the chosen uploaded id per source ptr (avoids re-appending duplicates).
        std::unordered_map<const double*, int> src_up;
        auto add_src = [&](const double* ptr, int size) -> int {
            auto sit = src_up.find(ptr);
            if (sit != src_up.end()) return sit->second;
            auto pit = opidx.find(ptr);
            if (pit != opidx.end() && !p.op_formed[pit->second]) { src_up.emplace(ptr, pit->second); return pit->second; }
            std::vector<int>& bucket = ophash[chash(ptr, size)];
            for (int cand : bucket)
                if (!p.op_formed[cand] && p.op_size[cand] == size &&
                    std::memcmp(p.op_data[cand], ptr, static_cast<std::size_t>(size) * sizeof(double)) == 0) {
                    src_up.emplace(ptr, cand);
                    return cand;
                }
            const int id = static_cast<int>(p.op_data.size());
            p.op_data.push_back(ptr);
            p.op_size.push_back(size);
            p.op_formed.push_back(0);  // an uploaded forming input
            bucket.push_back(id);
            src_up.emplace(ptr, id);
            auto ff = op_family.find(ptr);
            if (ff != op_family.end()) p.op_fam[ff->second] += size;
            return id;
        };
        // Pass B: emit each formed block's reductions (sources uploaded via add_src). Record each
        // formed op's contiguous [lo,hi) range in p.form for the per-chunk slicing below.
        std::unordered_map<int, std::pair<int, int>> frange;
        for (int i = 0; i < n0; ++i) {
            if (!p.op_formed[i]) continue;
            const int lo = static_cast<int>(p.form.size());
            for (const CompFormRed& r : h.comp_forms.at(p.op_data[i]))
                p.form.push_back({i, add_src(r.src, r.rows * r.cols), r.w, r.transpose, r.rows, r.cols});
            frange.emplace(i, std::make_pair(lo, static_cast<int>(p.form.size())));
        }
        // M3a: per-chunk forming entries (ROLLING mode only) — each chunk's formed blocks resolved
        // to their window offsets. A block used by k chunks is re-formed k times (per apply); term
        // construction clusters a comp-op's terms, so cross-chunk repetition stays bounded.
        for (auto& ck : p.chunks) {
            if (p.form_resident) break;
            ck.f_lo = static_cast<int>(p.cform.size());
            for (int w = ck.w_lo; w < ck.w_hi; ++w) {
                const auto it = frange.find(p.cwin_op[w]);
                if (it == frange.end()) continue;  // no contributions → the zeroed window slot IS the value
                for (int j = it->second.first; j < it->second.second; ++j) {
                    const GpuCompBsPlan::Form& f = p.form[j];
                    p.cform.push_back({p.cwin_off[w], f.src_op, f.w, f.transpose, f.rows, f.cols});
                }
            }
            ck.f_hi = static_cast<int>(p.cform.size());
        }
    }
    if (prof_level() >= 3)  // plan phase timings — deep debug only
        std::fprintf(stderr,
                     "    [debug] plan phase1(par) %.1f · phase2a(dedup) %.1f · phase2b(write) %.1f · "
                     "stage3(recipe) %.1f s\n",
                     t_p1, t_p2a, t_p2b, bsprof_now() - _ts3);

    if (dbg_plan) {  // host-memory breakdown of the per-bond GPU plan
        auto mb = [](std::size_t n, std::size_t sz) { return n * sz / 1048576.0; };
        std::size_t op_b = 0;
        for (int s : p.op_size) op_b += static_cast<std::size_t>(s) * sizeof(double);
        std::fprintf(stderr,
            "[PLAN] ML=%d MR=%d nterm=%d terms=%.0fMB | g1=%zu(%.0fMB) g2=%zu(%.0fMB) red=%zu(%.0fMB) "
            "tps_peak=%.0fMB opdata=%.0fMB | total_U=%d total_V=%d(%.0fMB) chunks=%zu\n",
            ML, MR, nterm, mb(terms.size(), sizeof(Term)), p.g1.size(),
            mb(p.g1.size(), sizeof(GpuCompBsPlan::G1)), p.g2.size(),
            mb(p.g2.size(), sizeof(GpuCompBsPlan::G2)), p.red.size(),
            mb(p.red.size(), sizeof(GpuCompBsPlan::Red)), tps_peak_b / 1048576.0, op_b / 1048576.0,
            p.total_U, p.total_V, mb(p.total_U + p.total_V, sizeof(double)), p.chunks.size());
    }
    // Plan-stability probe (emitted whenever profiling is on, e.g. profile=True in hpc/benzene_gpu_1000.py):
    // the matvec plan is a pure function of (terms, Ls, Rs); terms is sweep-invariant (orbital partition),
    // so plan reuse across sweeps hinges on the L/R SECTOR layout. setH = hash of the sorted QN set (n,2sz);
    // dimH = QN set + dims. Across sweeps at a bond (match by ML/MR/nterm): dimH stable ⇒ full plan reuse;
    // setH stable, dimH not ⇒ structure reuse (restamp dims); both varying ⇒ no caching (the measured case).
    if (prof_level() >= 3) {  // plan signature (op counts + determinism hashes) — deep debug only
        auto hsec = [](const std::vector<SecRange>& S, bool withdim) -> std::uint64_t {
            std::vector<std::array<int, 3>> v;
            v.reserve(S.size());
            for (const SecRange& s : S) v.push_back({s.q.n, s.q.two_sz, withdim ? s.len : 0});
            std::sort(v.begin(), v.end());
            std::uint64_t h = 1469598103934665603ull;
            for (const auto& a : v)
                for (int x : a) h = (h ^ static_cast<unsigned int>(x)) * 1099511628211ull;
            return h;
        };
        const std::uint64_t setH = hsec(Ls, false) * 31 + hsec(Rs, false);
        const std::uint64_t dimH = hsec(Ls, true) * 31 + hsec(Rs, true);
        std::fprintf(stderr,
            "    [debug] plan ML=%d MR=%d nterm=%d nL=%d nR=%d g1=%zu g2=%zu red=%zu nop=%zu "
            "setH=%016llx dimH=%016llx\n",
            ML, MR, nterm, nL, nR, p.g1.size(), p.g2.size(), p.red.size(), p.op_data.size(),
            static_cast<unsigned long long>(setH), static_cast<unsigned long long>(dimH));
    }
    return p;
}

// Pack a DotBlockVec into the plan's canonical packed Ψ layout (in[cc] lookup, then copy in plan
// order). Blocks not in this bond's basis (stale guess) are left zero.
std::vector<double> CompBatched::pack_psi(const GpuCompBsPlan& plan, const DotBlockVec& psi) const {
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;
    const SZ kdot[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
    std::map<int, int> lOf, rOf;
    for (int i = 0; i < static_cast<int>(Ls.size()); ++i) lOf[Ls[i].start] = i;
    for (int j = 0; j < static_cast<int>(Rs.size()); ++j) rOf[Rs[j].start] = j;
    std::array<std::map<std::pair<int, int>, const DenseMatrix*>, 16> in;
    for (int cc = 0; cc < 16; ++cc)
        for (const BlockVec::Blk& bk : psi.blk[cc].blocks) {
            const auto li = lOf.find(bk.r0), ri = rOf.find(bk.c0);
            if (li != lOf.end() && ri != rOf.end()) in[cc][{li->second, ri->second}] = &bk.m;
        }
    std::vector<double> P(plan.total_psi, 0.0);
    int bi = 0;
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const int cc = c1 * 4 + c2;
            const SZ tcc = h.target - kdot[c1] - kdot[c2];
            for (int li = 0; li < static_cast<int>(Ls.size()); ++li)
                for (int rj = 0; rj < static_cast<int>(Rs.size()); ++rj) {
                    if (Ls[li].q + Rs[rj].q != tcc) continue;
                    const GpuCompBsPlan::Blk& b = plan.psi_blk[bi++];
                    auto it = in[cc].find({li, rj});
                    if (it != in[cc].end())
                        std::copy(it->second->data().begin(), it->second->data().end(),
                                  P.begin() + b.off);
                }
        }
    return P;
}

// Unpack a packed σ into a DotBlockVec with the canonical structure (same order as plan.sig_blk).
DotBlockVec CompBatched::unpack_sig(const GpuCompBsPlan& plan, const std::vector<double>& S) const {
    const std::vector<SecRange>& Ls = h.sysSecs;
    const std::vector<SecRange>& Rs = h.envSecs;
    const SZ kdot[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
    DotBlockVec sig;
    int bi = 0;
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const int cc = c1 * 4 + c2;
            const SZ tcc = h.target - kdot[c1] - kdot[c2];
            for (int li = 0; li < static_cast<int>(Ls.size()); ++li)
                for (int rj = 0; rj < static_cast<int>(Rs.size()); ++rj) {
                    if (Ls[li].q + Rs[rj].q != tcc) continue;
                    const GpuCompBsPlan::Blk& b = plan.sig_blk[bi++];
                    DenseMatrix m(b.rows, b.cols, 0.0);
                    std::copy(S.begin() + b.off, S.begin() + b.off + b.rows * b.cols,
                              m.data().begin());
                    sig.blk[cc].blocks.push_back({Ls[li].start, Rs[rj].start, std::move(m)});
                }
        }
    return sig;
}

// CPU replay of a GpuCompBsPlan (validates the plan == apply_bs; also the GPU executor's
// reference). Packs psi, runs the stage-1/stage-2 GEMMs + ζ-reduction on raw packed buffers
// (exactly the device kernels' arithmetic), unpacks σ.
DotBlockVec CompBatched::apply_bs_via_plan(const GpuCompBsPlan& plan, const DotBlockVec& psi) const {
    std::vector<double> P = pack_psi(plan, psi);
    std::vector<double> U(plan.total_U, 0.0), V(plan.total_V, 0.0), S(plan.total_sig, 0.0);
    // Process terms chunk-by-chunk: zero the REUSED U/V buffers, run the chunk's g1→U / g2→V, then
    // accumulate ζ·V into the (persistent) σ. Mirrors GpuCompBs::apply so it stays the GPU oracle.
    for (const GpuCompBsPlan::Chunk& ck : plan.chunks) {
        std::fill(U.begin(), U.end(), 0.0);
        std::fill(V.begin(), V.end(), 0.0);
        // Stage 1: U[u] = sgn · A · op(B).
        for (int gi = ck.g1_lo; gi < ck.g1_hi; ++gi) {
            const GpuCompBsPlan::G1& e = plan.g1[gi];
            const double* A = P.data() + e.a_off;
            double* C = U.data() + e.u_off;
            if (e.b_op < 0) {  // identity copy
                for (int i = 0; i < e.rows; ++i)
                    for (int j = 0; j < e.cols; ++j) C[i * e.cols + j] += e.sgn * A[i * e.a_ld + j];
                continue;
            }
            const double* B = plan.op_data[e.b_op];
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += A[i * e.a_ld + kk] *
                             (e.transB ? B[j * e.b_ld + kk] : B[kk * e.b_ld + j]);
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // Stage 2: V[v] = sgn · op(A) · U[b]. (sgn = the P2-V6 odd-h.c. column parity.)
        for (int gi = ck.g2_lo; gi < ck.g2_hi; ++gi) {
            const GpuCompBsPlan::G2& e = plan.g2[gi];
            const double* B = U.data() + e.b_off;
            double* C = V.data() + e.v_off;
            if (e.a_op < 0) {  // identity copy
                for (int i = 0; i < e.rows * e.cols; ++i) C[i] += B[i];
                continue;
            }
            const double* A = plan.op_data[e.a_op];
            for (int i = 0; i < e.rows; ++i)
                for (int j = 0; j < e.cols; ++j) {
                    double s = 0.0;
                    for (int kk = 0; kk < e.k; ++kk)
                        s += (e.transA ? A[kk * e.a_ld + i] : A[i * e.a_ld + kk]) * B[kk * e.cols + j];
                    C[i * e.cols + j] += e.sgn * s;
                }
        }
        // ζ-reduction: σ[s] += ζ · V[v].
        for (int ri = ck.red_lo; ri < ck.red_hi; ++ri) {
            const GpuCompBsPlan::Red& r = plan.red[ri];
            const double* Vp = V.data() + r.v_off;
            double* Sp = S.data() + r.s_off;
            for (int i = 0; i < r.rows * r.cols; ++i) Sp[i] += r.zeta * Vp[i];
        }
    }
    return unpack_sig(plan, S);
}

DotBlockVec CompBatched::diagonal_bs() const {
    const SZ kDot[4] = {SZ{0, 0}, SZ{1, 1}, SZ{1, -1}, SZ{2, 0}};
    // Same per-operator diagonal extraction as diagonal() (cached by pointer + parity flag).
    // par (P2-V6): apply the odd-h.c. column parity (-1)^{N(sec)} per diagonal sector — the sign
    // the former scaledOL copy carried in its data (terms now point at the ORIGINAL operator).
    auto bsdiag = [](const BlockSparseOp* p, const std::vector<SecRange>& secs, int dim, bool par) {
        std::vector<double> v(dim, 0.0);
        if (!p) {
            std::fill(v.begin(), v.end(), 1.0);  // identity
            return v;
        }
        for (int i = 0; i < p->nblocks(); ++i)
            if (p->bra[i] == p->ket[i]) {
                const SecRange& sr = secs[p->bra[i]];
                const double sg = (par && (sr.q.n & 1)) ? -1.0 : 1.0;
                for (int x = 0; x < sr.len; ++x)
                    v[sr.start + x] =
                        sg * (p->shell() ? p->blk[i](x, 0) : p->blk[i](x, x));  // compact shell: blk IS the diag
            }
        return v;
    };
    std::map<std::pair<const BlockSparseOp*, bool>, std::vector<double>> Lc;
    std::map<const BlockSparseOp*, std::vector<double>> Rc;
    auto getL = [&](const BlockSparseOp* p, bool par) -> const std::vector<double>& {
        auto it = Lc.find({p, par});
        return it != Lc.end() ? it->second
                              : Lc.emplace(std::make_pair(p, par), bsdiag(p, h.sysSecs, ML, par)).first->second;
    };
    auto getR = [&](const BlockSparseOp* p) -> const std::vector<double>& {
        auto it = Rc.find(p);
        return it != Rc.end() ? it->second : Rc.emplace(p, bsdiag(p, h.envSecs, MR, false)).first->second;
    };

    // Canonical target structure: per dot pair (c1,c2), the (L-sec,R-sec) blocks with
    // L.q + R.q == target − q_dot(c1) − q_dot(c2) (== DotBlockVec::from_dense's block set), zeroed.
    DotBlockVec dv;
    for (int c1 = 0; c1 < 4; ++c1)
        for (int c2 = 0; c2 < 4; ++c2) {
            const SZ tgt = h.target - kDot[c1] - kDot[c2];
            BlockVec& bv = dv.blk[c1 * 4 + c2];
            for (const SecRange& ls : h.sysSecs)
                for (const SecRange& rs : h.envSecs)
                    if (ls.q + rs.q == tgt)
                        bv.blocks.push_back({ls.start, rs.start, DenseMatrix(ls.len, rs.len, 0.0)});
        }
    // Accumulate the diagonal terms straight into the blocks (same arithmetic as diagonal()).
    // PARALLEL OVER BLOCKS: group the diagonal dot-transition terms per cc and pre-fill the
    // diag caches sequentially (the maps are not thread-safe; the parallel region then only
    // find()s), so each block is written by exactly one thread with the per-term accumulation
    // order unchanged → bit-identical to the sequential loop. This was ~1-2 s/bond of the
    // unattributed matvec.host "(other)" at M=3000.
    std::array<std::vector<const Term*>, 16> diag_terms;
    for (const Term& t : terms) {
        if (t.c1 != t.c1p || t.c2 != t.c2p) continue;  // only diagonal dot transitions
        getL(t.OL, t.hc && t.odd && t.OL);  // pre-fill the caches (sequential)
        getR(t.OR);
        diag_terms[t.c1 * 4 + t.c2].push_back(&t);
    }
    for (int cc = 0; cc < 16; ++cc) {
        const std::vector<const Term*>& tl = diag_terms[cc];
        if (tl.empty()) continue;
        BlockVec& bv = dv.blk[cc];
#pragma omp parallel for schedule(dynamic, 1)
        for (std::size_t bi = 0; bi < bv.blocks.size(); ++bi) {
            BlockVec::Blk& blk = bv.blocks[bi];
            for (const Term* tp : tl) {
                const Term& t = *tp;
                const std::vector<double>& OL = getL(t.OL, t.hc && t.odd && t.OL);
                const std::vector<double>& OR = getR(t.OR);
                for (int i = 0; i < blk.m.rows(); ++i) {
                    const double wl = t.w * OL[blk.r0 + i];
                    if (wl == 0.0) continue;
                    for (int j = 0; j < blk.m.cols(); ++j) blk.m(i, j) += wl * OR[blk.c0 + j];
                }
            }
        }
    }
    return dv;
}

void compb_prof_print() {
    using namespace fbprof;
    if (!on()) return;
    std::fprintf(stderr, "[COMPB] build (µ-term expansion + scaledOL + sort) = %.1fs\n", t_bld_terms);
    t_bld_terms = 0;
}

}  // namespace dmrg
