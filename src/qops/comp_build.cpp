// build_comp: assemble the per-bond four-operator µ-term list (CompH) for the two-site
// superblock L | c1 | c2 | R — the dot-extended sys/env factors, the internal-coupling
// terms that reuse the STORED block operators, the cross sys⊗env families, and the
// device-forming recipes for the complementary operators. Pure host term assembly; the
// executor/plan side lives in comp.cpp / comp_plan.cpp.
#include "qops/comp.hpp"

#include <array>
#include <vector>

#include "common/cprof.hpp"
#include "common/site.hpp"  // make_site_operators (centre-site parity dot for the relocated coupling)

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
                                  /*projC=*/nullptr, /*projOut=*/nullptr, /*keep_h_fold=*/false,
                                  /*skip_pq=*/false, comp_shell); }
    { CProfScope _e("build/env");
      h.env = build_env_dotblocks(Rb, c2, ints, envExt, /*with_factors=*/true, sys_normal, /*both=*/false,
                                  /*only_h=*/false, /*projC=*/nullptr, /*projOut=*/nullptr,
                                  /*keep_h_fold=*/false, /*skip_pq=*/false, comp_shell); }
    // Device-forming recipe for comp-S (per comp-S output block: Σ w·op(src) from the stored ops).
    // The host comp-S (h.sys/env.S) stays as the plan STRUCTURE + the CPU apply_bs reference;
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
    // Sector ranges of the L block (qn_L(l) = sys.qn[l*4]) and R block (qn_R(r) = env.qn[r]) —
    // the bases the block-sparse O^L / O^R factors live on.
    std::vector<SZ> lq(h.ML), rq(h.MR);
    for (int l = 0; l < h.ML; ++l) lq[l] = h.sys.qn[l * 4];
    for (int r = 0; r < h.MR; ++r) rq[r] = h.env.qn[r];
    h.sysSecs = sector_ranges(lq);
    h.envSecs = sector_ranges(rq);

    // sys⊗env factor product → Quad. contract + optional h.c. Fac::ptr() is borrow-transparent:
    // a borrow-fac contributes the STORED operator pointer — the plan's add_op dedups by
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

    // Lb↔c1 internal coupling (1-index a†·S and S·a†, 2-index A·comp_P and B·comp_Q),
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
        // Base-only storage (KY09 §III.A), mirroring the 2-index family emission below: the (q,p)
        // term of the full ordered sum equals the (p,q) one for A·P (A_qp=−A_pq AND P^c1_qp=−P^c1_pq
        // ⇒ ×2) and its h.c. for B·Q (B_qp=B_pq^T, Q^c1_qp=Q^c1_pq^T ⇒ the hc=true Quad). Diagonal μ:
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
        // Base-only storage (KY09 §III.A): see the sys coupling above (×2 for A·P, hc partner for B·Q).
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
    // Summing the canonical half this way is exactly the all-ordered-pairs sum; only the stored
    // operator set halves. NC/CN swap which side holds the normal (A,B) vs complementary (P,Q) factor.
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
            for (const Fac& f : d.facs) tagbs(f.ref(), fam);  // borrow-transparent: ref() = stored block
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

}  // namespace dmrg
