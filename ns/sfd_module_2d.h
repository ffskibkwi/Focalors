#pragma once

#include "base/domain/domain2d.h"
#include "base/domain/variable2d.h"
#include "base/field/field2.h"

#include <complex>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

/**
 * @brief Configuration for Encapsulated Selective Frequency Damping (Jordi et al., 2014).
 *
 * Continuous system:
 *   dq/dt     = N(q) - chi * (q - q_bar)
 *   dq_bar/dt = (q - q_bar) / delta
 *
 * Encapsulated operator-splitting step after unmodified NS step q* = Phi_dt(q^n):
 *   kappa = chi + 1 / delta
 *   alpha = (1 - exp(-kappa * dt)) / kappa = -expm1(-kappa * dt) / kappa
 *   q^{n+1}     = q*     - (chi * alpha)   * (q* - q_bar^n)
 *   q_bar^{n+1} = q_bar^n + (alpha / delta) * (q* - q_bar^n)
 */
struct SFDConfig
{
    bool   enabled = false;
    double chi     = 0.0; // Feedback damping coefficient (> 0 when enabled)
    double delta   = 0.0; // Low-pass filter width (> 0 when enabled; cutoff omega_c = 1/delta)
};

struct SFDMetrics
{
    bool   initialized    = false;
    bool   forcing_active = false; // True only on steps where SFD coupling was actually applied (false on lazy-init step)
    double diff_u_linf    = 0.0;   // max |u* - u_bar|
    double diff_v_linf    = 0.0;   // max |v* - v_bar|
    double diff_linf      = 0.0;   // max(diff_u_linf, diff_v_linf)
    double diff_l2        = 0.0;   // area-weighted L2 norm sqrt(sum((du^2 + dv^2) * hx * hy))
    double forcing_linf   = 0.0;   // chi * diff_linf (physical damping forcing rate [U/T])
    double u_weight       = 0.0;   // w_q   = chi * alpha
    double bar_weight     = 0.0;   // w_bar = alpha / delta
};

class SFDModule2D
{
public:
    SFDModule2D() = default;
    SFDModule2D(Variable2D* in_u_var, Variable2D* in_v_var, const SFDConfig& in_cfg);

    void init(Variable2D* in_u_var, Variable2D* in_v_var, const SFDConfig& in_cfg);
    void set_config(const SFDConfig& in_cfg);
    void disable();

    /**
     * @brief Mark the filter uninitialized so the next post-projection apply() lazily sets q_bar := q*.
     *        Intended for cold starts or after injecting an unprojected perturbation.
     */
    void reset_filter();

    /**
     * @brief Immediately synchronize q_bar <- q without deferring damping on the next step.
     *        Implements periodic filter reset (Liguori et al., 2021) on a divergence-free velocity state.
     */
    void sync_filter_to_current();
    void initialize_filter_from_current();

    /**
     * @brief Persist or restore the filtered state (u_sfd_bar, v_sfd_bar) for exact checkpoint/restart.
     *
     * write_filter_csv writes <dir>/u_sfd_bar_<step_tag>_<domain>.csv and v_sfd_bar_<step_tag>_<domain>.csv
     * with 17-digit precision (returns false if filter has not been initialized).
     * read_filter_csv returns false when no filter files exist for step_tag, returns true when all domains
     * are loaded cleanly, and throws std::runtime_error on partial/corrupted/dimension-mismatched files.
     */
    bool write_filter_csv(const std::string& dir, const std::string& step_tag) const;
    bool read_filter_csv(const std::string& dir, const std::string& step_tag);

    bool              is_enabled() const { return cfg.enabled; }
    bool              is_initialized() const { return filter_initialized; }
    const SFDConfig&  get_config() const { return cfg; }
    const SFDMetrics& get_last_metrics() const { return last_metrics; }

    /**
     * @brief Apply the exact 2x2 matrix-exponential SFD coupling to (u, v) and (u_bar, v_bar).
     *
     * Must be called immediately after pressure projection + boundary sync so q* is strictly
     * divergence-free. On the first call after init/reset, lazily sets q_bar := q* without
     * modifying q* (guarantees exact discrete divergence preservation even on cold start).
     * Caller must refresh velocity physical/shared/diagonal boundaries after apply() returns.
     */
    SFDMetrics apply(double dt);

    // Pure analytical helpers for parameter selection and unit verification.
    static void validate_config(const SFDConfig& in_cfg);
    static void compute_splitting_weights(double chi, double delta, double dt, double& w_q, double& w_bar);

    /**
     * @brief Exact Routh-Hurwitz necessary & sufficient stability check for continuous SFD
     *        applied to an unstable complex eigenmode lambda = gamma + i * omega (gamma > 0).
     */
    static bool check_linear_stability(double gamma, double omega, double chi, double delta);

    /**
     * @brief Apply one exact encapsulated SFD step to a scalar complex test pair (q, q_bar)
     *        evolving under dq/dt = (gamma + i * omega) * q with exact propagator exp(lambda*dt).
     */
    static void step_scalar_complex(std::complex<double>& q,
                                    std::complex<double>& q_bar,
                                    std::complex<double>  lambda,
                                    double                chi,
                                    double                delta,
                                    double                dt);

    /**
     * @brief Spectral radius rho(M) of the 2x2 discrete encapsulated amplification matrix
     *        M = exp(L * dt) * diag(exp(lambda * dt), 1). Stabilized iff rho(M) < 1.
     */
    static double compute_discrete_spectral_radius(std::complex<double> lambda,
                                                   double               chi,
                                                   double               delta,
                                                   double               dt);

private:
    void allocate_filter_storage();
    void copy_velocity_to_filter();

    Variable2D*                   u_var = nullptr;
    Variable2D*                   v_var = nullptr;
    std::vector<Domain2DUniform*> domains;

    SFDConfig  cfg;
    bool       filter_initialized = false;
    SFDMetrics last_metrics;

    std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> u_bar_map;
    std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> v_bar_map;
};
