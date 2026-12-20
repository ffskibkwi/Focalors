#include "sfd_module_2d.h"

#include "base/parallel/omp/enable_openmp.h"
#include "io/csv_numeric_parse.h"
#include "io/csv_writer_2d.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

SFDModule2D::SFDModule2D(Variable2D* in_u_var, Variable2D* in_v_var, const SFDConfig& in_cfg)
{
    init(in_u_var, in_v_var, in_cfg);
}

void SFDModule2D::validate_config(const SFDConfig& in_cfg)
{
    if (!in_cfg.enabled)
        return;

    if (!std::isfinite(in_cfg.chi) || in_cfg.chi <= 0.0)
        throw std::invalid_argument("SFDModule2D: chi must be finite and > 0 when SFD is enabled.");
    if (!std::isfinite(in_cfg.delta) || in_cfg.delta <= 0.0)
        throw std::invalid_argument("SFDModule2D: delta must be finite and > 0 when SFD is enabled.");
}

void SFDModule2D::compute_splitting_weights(double chi, double delta, double dt, double& w_q, double& w_bar)
{
    if (!std::isfinite(chi) || chi <= 0.0)
        throw std::invalid_argument("SFDModule2D::compute_splitting_weights: chi must be finite and > 0.");
    if (!std::isfinite(delta) || delta <= 0.0)
        throw std::invalid_argument("SFDModule2D::compute_splitting_weights: delta must be finite and > 0.");
    if (!std::isfinite(dt) || dt <= 0.0)
        throw std::invalid_argument("SFDModule2D::compute_splitting_weights: dt must be finite and > 0.");

    const double inv_delta = 1.0 / delta;
    const double kappa     = chi + inv_delta;
    // Use expm1 for machine precision when kappa * dt << 1
    const double alpha = -std::expm1(-kappa * dt) / kappa;
    w_q                = chi * alpha;
    w_bar              = inv_delta * alpha;
}

bool SFDModule2D::check_linear_stability(double gamma, double omega, double chi, double delta)
{
    if (!std::isfinite(gamma) || !std::isfinite(omega) || !std::isfinite(chi) || !std::isfinite(delta))
        return false;
    if (chi <= 0.0 || delta <= 0.0)
        return false;
    if (gamma <= 0.0)
        return true;

    const double omega_c = 1.0 / delta;
    if (chi <= gamma)
        return false;

    const double a_r = chi + omega_c - gamma;
    if (a_r <= 0.0)
        return false;

    // Exact Routh-Hurwitz condition for complex quadratic mu^2 + (chi + wc - gamma - i*w) mu - (gamma + i*w)*wc = 0:
    //   omega^2 * (chi - gamma) > gamma * (chi + omega_c - gamma)^2
    return (omega * omega) * (chi - gamma) > gamma * (a_r * a_r);
}

void SFDModule2D::step_scalar_complex(std::complex<double>& q,
                                      std::complex<double>& q_bar,
                                      std::complex<double>  lambda,
                                      double                chi,
                                      double                delta,
                                      double                dt)
{
    double w_q   = 0.0;
    double w_bar = 0.0;
    compute_splitting_weights(chi, delta, dt, w_q, w_bar);

    const std::complex<double> q_star = std::exp(lambda * dt) * q;
    const std::complex<double> diff   = q_star - q_bar;
    q                                 = q_star - w_q * diff;
    q_bar                             = q_bar + w_bar * diff;
}

double SFDModule2D::compute_discrete_spectral_radius(std::complex<double> lambda, double chi, double delta, double dt)
{
    double w_q   = 0.0;
    double w_bar = 0.0;
    compute_splitting_weights(chi, delta, dt, w_q, w_bar);

    const std::complex<double> g   = std::exp(lambda * dt);
    const std::complex<double> m11 = (1.0 - w_q) * g;
    const std::complex<double> m12 = w_q;
    const std::complex<double> m21 = w_bar * g;
    const std::complex<double> m22 = 1.0 - w_bar;

    const std::complex<double> tr   = m11 + m22;
    const std::complex<double> det  = m11 * m22 - m12 * m21;
    const std::complex<double> disc = std::sqrt(tr * tr - 4.0 * det);
    const std::complex<double> e1   = 0.5 * (tr + disc);
    const std::complex<double> e2   = 0.5 * (tr - disc);
    return std::max(std::abs(e1), std::abs(e2));
}

void SFDModule2D::init(Variable2D* in_u_var, Variable2D* in_v_var, const SFDConfig& in_cfg)
{
    if (in_u_var == nullptr || in_v_var == nullptr)
        throw std::invalid_argument("SFDModule2D::init: u_var and v_var must not be null.");
    if (in_u_var->geometry == nullptr || in_u_var->geometry != in_v_var->geometry)
        throw std::invalid_argument("SFDModule2D::init: u_var and v_var must share a valid Geometry2D.");

    validate_config(in_cfg);

    u_var              = in_u_var;
    v_var              = in_v_var;
    domains            = u_var->geometry->domains;
    cfg                = in_cfg;
    filter_initialized = false;
    last_metrics       = SFDMetrics{};

    if (cfg.enabled)
        allocate_filter_storage();
}

void SFDModule2D::set_config(const SFDConfig& in_cfg)
{
    validate_config(in_cfg);
    cfg = in_cfg;
    if (cfg.enabled && u_bar_map.empty())
        allocate_filter_storage();
}

void SFDModule2D::disable()
{
    cfg.enabled = false;
}

void SFDModule2D::reset_filter()
{
    filter_initialized = false;
    last_metrics       = SFDMetrics{};
}

void SFDModule2D::allocate_filter_storage()
{
    u_bar_map.clear();
    v_bar_map.clear();

    for (Domain2DUniform* domain : domains)
    {
        const field2& u = *u_var->field_map.at(domain);
        const field2& v = *v_var->field_map.at(domain);
        u_bar_map[domain] = std::make_unique<field2>(u.get_nx(), u.get_ny(), u.get_name() + "_sfd_bar");
        v_bar_map[domain] = std::make_unique<field2>(v.get_nx(), v.get_ny(), v.get_name() + "_sfd_bar");
        u_bar_map[domain]->clear(0.0);
        v_bar_map[domain]->clear(0.0);
    }
}

void SFDModule2D::copy_velocity_to_filter()
{
    for (Domain2DUniform* domain : domains)
    {
        const field2& u     = *u_var->field_map.at(domain);
        const field2& v     = *v_var->field_map.at(domain);
        field2&       u_bar = *u_bar_map.at(domain);
        field2&       v_bar = *v_bar_map.at(domain);

        const int nu = u.get_size_n();
        const int nv = v.get_size_n();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nu >= 32768)
#endif
        for (int idx = 0; idx < nu; ++idx)
            u_bar.value[idx] = u.value[idx];

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nv >= 32768)
#endif
        for (int idx = 0; idx < nv; ++idx)
            v_bar.value[idx] = v.value[idx];
    }
}

void SFDModule2D::sync_filter_to_current()
{
    if (u_var == nullptr || v_var == nullptr)
        throw std::runtime_error("SFDModule2D::sync_filter_to_current: module not initialized.");
    if (u_bar_map.empty())
        allocate_filter_storage();
    copy_velocity_to_filter();
    filter_initialized          = true;
    last_metrics                = SFDMetrics{};
    last_metrics.initialized    = true;
    last_metrics.forcing_active = false;
}

void SFDModule2D::initialize_filter_from_current()
{
    sync_filter_to_current();
}

bool SFDModule2D::write_filter_csv(const std::string& dir, const std::string& step_tag) const
{
    if (!filter_initialized || u_bar_map.empty() || v_bar_map.empty())
        return false;

    for (Domain2DUniform* domain : domains)
    {
        field2& u_bar = *u_bar_map.at(domain);
        field2& v_bar = *v_bar_map.at(domain);
        const std::string u_base = dir + "/u_sfd_bar_" + step_tag + "_" + domain->name;
        const std::string v_base = dir + "/v_sfd_bar_" + step_tag + "_" + domain->name;
        if (!IO::write_csv(u_bar, u_base))
            return false;
        if (!IO::write_csv(v_bar, v_base))
            return false;
    }
    return true;
}

bool SFDModule2D::read_filter_csv(const std::string& dir, const std::string& step_tag)
{
    if (u_var == nullptr || v_var == nullptr)
        throw std::runtime_error("SFDModule2D::read_filter_csv: module not initialized.");

    namespace fs = std::filesystem;
    std::size_t present_count  = 0;
    const std::size_t expected = domains.size() * 2;
    for (Domain2DUniform* domain : domains)
    {
        if (fs::exists(fs::path(dir) / ("u_sfd_bar_" + step_tag + "_" + domain->name + ".csv")))
            ++present_count;
        if (fs::exists(fs::path(dir) / ("v_sfd_bar_" + step_tag + "_" + domain->name + ".csv")))
            ++present_count;
    }

    if (present_count == 0)
        return false;
    if (present_count != expected)
        throw std::runtime_error("SFDModule2D::read_filter_csv: incomplete filter checkpoint in " + dir +
                                 " for step " + step_tag + " (found " + std::to_string(present_count) + " of " +
                                 std::to_string(expected) + " domain files).");

    if (u_bar_map.empty())
        allocate_filter_storage();

    auto read_checked_field = [](field2& dst, const std::string& path) {
        std::ifstream infile(path);
        if (!infile.is_open())
            throw std::runtime_error("SFDModule2D::read_filter_csv: failed to open " + path);

        const int   nx = dst.get_nx();
        const int   ny = dst.get_ny();
        std::string line;
        int         row = 0;
        while (std::getline(infile, line))
        {
            if (line.empty())
                continue;
            if (row >= nx)
                throw std::runtime_error("SFDModule2D::read_filter_csv: too many rows in " + path +
                                         " (expected " + std::to_string(nx) + ").");
            std::stringstream ss(line);
            std::string       token;
            int               col = 0;
            while (std::getline(ss, token, ','))
            {
                if (col >= ny)
                    throw std::runtime_error("SFDModule2D::read_filter_csv: too many columns at row " +
                                             std::to_string(row) + " in " + path + " (expected " +
                                             std::to_string(ny) + ").");
                dst(row, col) = IO::detail::parse_csv_double(token);
                ++col;
            }
            if (col != ny)
                throw std::runtime_error("SFDModule2D::read_filter_csv: column count mismatch at row " +
                                         std::to_string(row) + " in " + path + " (expected " + std::to_string(ny) +
                                         ", got " + std::to_string(col) + ").");
            ++row;
        }
        if (row != nx)
            throw std::runtime_error("SFDModule2D::read_filter_csv: row count mismatch in " + path + " (expected " +
                                     std::to_string(nx) + ", got " + std::to_string(row) + ").");
    };

    for (Domain2DUniform* domain : domains)
    {
        read_checked_field(*u_bar_map.at(domain), dir + "/u_sfd_bar_" + step_tag + "_" + domain->name + ".csv");
        read_checked_field(*v_bar_map.at(domain), dir + "/v_sfd_bar_" + step_tag + "_" + domain->name + ".csv");
    }

    filter_initialized          = true;
    last_metrics                = SFDMetrics{};
    last_metrics.initialized    = true;
    last_metrics.forcing_active = false;
    return true;
}

SFDMetrics SFDModule2D::apply(double dt)
{
    if (!cfg.enabled)
        return last_metrics;

    if (u_var == nullptr || v_var == nullptr)
        throw std::runtime_error("SFDModule2D::apply: module not initialized.");

    double w_q   = 0.0;
    double w_bar = 0.0;
    compute_splitting_weights(cfg.chi, cfg.delta, dt, w_q, w_bar);

    if (!filter_initialized)
    {
        if (u_bar_map.empty())
            allocate_filter_storage();
        copy_velocity_to_filter();
        filter_initialized          = true;
        last_metrics                = SFDMetrics{};
        last_metrics.initialized    = true;
        last_metrics.forcing_active = false;
        last_metrics.u_weight       = w_q;
        last_metrics.bar_weight     = w_bar;
        return last_metrics;
    }

    double diff_u_linf = 0.0;
    double diff_v_linf = 0.0;
    double diff_l2_sq  = 0.0;

    for (Domain2DUniform* domain : domains)
    {
        field2&      u         = *u_var->field_map.at(domain);
        field2&      v         = *v_var->field_map.at(domain);
        field2&      u_bar     = *u_bar_map.at(domain);
        field2&      v_bar     = *v_bar_map.at(domain);
        const double cell_area = domain->hx * domain->hy;

        const int nu     = u.get_size_n();
        double    du_max = 0.0;
        double    du_sq  = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : du_max) reduction(+ : du_sq) if (nu >= 32768)
#endif
        for (int idx = 0; idx < nu; ++idx)
        {
            const double q_star = u.value[idx];
            const double q_b    = u_bar.value[idx];
            const double diff   = q_star - q_b;
            u.value[idx]        = q_star - w_q * diff;
            u_bar.value[idx]    = q_b + w_bar * diff;
            du_max              = std::max(du_max, std::abs(diff));
            du_sq += diff * diff;
        }

        const int nv     = v.get_size_n();
        double    dv_max = 0.0;
        double    dv_sq  = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : dv_max) reduction(+ : dv_sq) if (nv >= 32768)
#endif
        for (int idx = 0; idx < nv; ++idx)
        {
            const double q_star = v.value[idx];
            const double q_b    = v_bar.value[idx];
            const double diff   = q_star - q_b;
            v.value[idx]        = q_star - w_q * diff;
            v_bar.value[idx]    = q_b + w_bar * diff;
            dv_max              = std::max(dv_max, std::abs(diff));
            dv_sq += diff * diff;
        }

        diff_u_linf = std::max(diff_u_linf, du_max);
        diff_v_linf = std::max(diff_v_linf, dv_max);
        diff_l2_sq += (du_sq + dv_sq) * cell_area;
    }

    last_metrics.initialized    = true;
    last_metrics.forcing_active = true;
    last_metrics.diff_u_linf    = diff_u_linf;
    last_metrics.diff_v_linf    = diff_v_linf;
    last_metrics.diff_linf      = std::max(diff_u_linf, diff_v_linf);
    last_metrics.diff_l2        = std::sqrt(diff_l2_sq);
    last_metrics.forcing_linf   = cfg.chi * last_metrics.diff_linf;
    last_metrics.u_weight       = w_q;
    last_metrics.bar_weight     = w_bar;
    return last_metrics;
}
