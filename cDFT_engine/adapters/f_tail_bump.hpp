#pragma once
//  cdft::FTailBump<Base> -- a bulk-only knob on the model's tail free energy:
//  it moves the bulk stiffness a = d(beta P)/d(rho) at one state and leaves
//  beta P, beta mu and the hard core there untouched.
//
//  ── what it is for ───────────────────────────────────────────────────────
//  research/cDFT_WDA_weight asks whether a functional's wall error is a BULK
//  error: once beta P and a equal the truth at the reservoir, is the wall
//  residual zero?  The knobs the FMSA mount has (tstar with d frozen, the
//  route) move beta P and a together, and at low density the truth a lies
//  outside everything they can reach once beta P is matched.  This adds the
//  missing independent direction:
//
//      Delta f(rho) = 1/2 n  dᵀ C d,     d = rho - rho_ref,   n = Sum_i rho_i
//
//  with C a symmetric matrix and rho_ref a fixed state (the reservoir).  At
//  rho_ref the bump and its gradient vanish, so f, beta mu and beta P there
//  are the base model's, and its Hessian is n_ref C:
//
//      Delta beta mu_i(rho_ref) = 0,   Delta beta P(rho_ref) = 0,
//      Delta (d beta P / d rho_j)(rho_ref) = Sum_i rho_ref,i n_ref C_ij
//
//  (one species: Delta a = rho_ref^2 C).  Away from rho_ref it is a cubic, so
//  a weighted-density functional sees it wherever its smoothed density leaves
//  the reservoir -- that is the point: it changes the bulk free energy, and
//  only through the free energy does it reach the wall.
//
//  ── what it touches ──────────────────────────────────────────────────────
//  beta_f_tail and its first through third piece derivatives, so every
//  path that reads the free energy (the functional's local term, its bulk
//  limit, the reservoir mu, the Hessian of the kernel rungs) sees the same
//  function. The smooth cubic preserves the base model's declared joins. Nothing else: diameters, potential, mean-field moment and the
//  RDA kernel are the base model's.  It is a mixin rather than a forwarding
//  wrapper so the mounted object is still a `Base` to every cast the apps
//  make (the FMSA table controls, for one).
//
//  Species splitting: one species at rho_ref with C equals two identical
//  species at rho_ref/2 each with every C_ij = C (n and Sum_ij C_ij d_i d_j
//  are unchanged), which `test_f_tail_bump` holds.
//
//  NOT a physical model.  It exists to probe the bulk-only hypothesis; the
//  apps print it in the run header and refuse it on a rung that never reads
//  beta_f_tail.

#include "cdft/bulk_model.hpp"

#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cdft {

template <class Base>
class FTailBump : public Base {
public:
    /// rho_ref: the state where the bump is flat (n_species entries).
    /// C: symmetric n_species x n_species, row-major.
    template <class... Args>
    FTailBump(std::vector<double> rho_ref, std::vector<double> C, Args&&... args)
        : Base(std::forward<Args>(args)...), ref_(std::move(rho_ref)), C_(std::move(C)) {
        const int ns = this->n_species();
        if (static_cast<int>(ref_.size()) != ns || static_cast<int>(C_.size()) != ns * ns)
            throw std::invalid_argument("FTailBump: rho_ref needs n_species entries and C n_species^2");
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < i; ++j)
                if (C_[i * ns + j] != C_[j * ns + i])
                    throw std::invalid_argument("FTailBump: C must be symmetric");
    }

    const std::vector<double>& bump_reference() const { return ref_; }
    const std::vector<double>& bump_matrix() const { return C_; }

    std::optional<double> beta_f_tail(const double* rho) const override {
        const auto f = Base::beta_f_tail(rho);
        if (!f) return f;
        double n, q;
        std::vector<double> Cd;
        terms(rho, n, q, Cd);
        return *f + 0.5 * n * q;
    }

    bool beta_f_tail_grad(const double* rho, double* grad) const override {
        if (!Base::beta_f_tail_grad(rho, grad)) return false;
        double n, q;
        std::vector<double> Cd;
        terms(rho, n, q, Cd);
        for (int k = 0; k < this->n_species(); ++k) grad[k] += 0.5 * q + n * Cd[k];
        return true;
    }

    bool beta_f_tail_hess(const double* rho, double* hess) const override {
        if (!Base::beta_f_tail_hess(rho, hess)) return false;
        const int ns = this->n_species();
        double n, q;
        std::vector<double> Cd;
        terms(rho, n, q, Cd);
        for (int k = 0; k < ns; ++k)
            for (int l = 0; l < ns; ++l) hess[k * ns + l] += Cd[k] + Cd[l] + n * C_[k * ns + l];
        return true;
    }

    bool beta_f_tail_third_piece(const double* rho, double* third) const override {
        if (!Base::beta_f_tail_third_piece(rho, third)) return false;
        const int ns = this->n_species();
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j)
                for (int k = 0; k < ns; ++k)
                    third[(static_cast<std::size_t>(i) * ns + j) * ns + k] +=
                        C_[i * ns + j] + C_[i * ns + k] + C_[j * ns + k];
        return true;
    }

private:
    // n = Sum rho, Cd = C d, q = dᵀ C d
    void terms(const double* rho, double& n, double& q, std::vector<double>& Cd) const {
        const int ns = this->n_species();
        n = 0.0;
        q = 0.0;
        Cd.assign(ns, 0.0);
        for (int i = 0; i < ns; ++i) n += rho[i];
        for (int i = 0; i < ns; ++i)
            for (int j = 0; j < ns; ++j) Cd[i] += C_[i * ns + j] * (rho[j] - ref_[j]);
        for (int i = 0; i < ns; ++i) q += (rho[i] - ref_[i]) * Cd[i];
    }

    std::vector<double> ref_;
    std::vector<double> C_;
};

}  // namespace cdft
