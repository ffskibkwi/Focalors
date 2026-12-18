#include "base/config.h"
#include "base/domain/domain3d.h"
#include "base/domain/geometry3d.h"
#include "base/domain/variable3d.h"
#include "base/field/field3.h"
#include "base/location_boundary.h"
#include "io/csv_handler.h"
#include "ns/ns_solver3d.h"
#include "pe/concat/concat_solver3d.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    double compute_velocity_residual(Variable3D& var, std::unordered_map<Domain3DUniform*, field3>& prev_map)
    {
        double total_diff_sq = 0.0;
        double total_norm_sq = 0.0;

        for (auto* domain : var.geometry->domains)
        {
            field3& curr = *var.field_map[domain];
            field3& prev = prev_map[domain];
            field3  diff = curr - prev;

            total_diff_sq += diff.squared_sum();
            total_norm_sq += curr.squared_sum();
        }

        return total_norm_sq > 1e-14 ? std::sqrt(total_diff_sq / total_norm_sq) : std::sqrt(total_diff_sq);
    }

    void update_prev_velocity(Variable3D& var, std::unordered_map<Domain3DUniform*, field3>& prev_map)
    {
        for (auto* domain : var.geometry->domains)
        {
            field3& curr = *var.field_map[domain];
            field3& prev = prev_map[domain];

            for (int i = 0; i < curr.get_nx(); ++i)
                for (int j = 0; j < curr.get_ny(); ++j)
                    for (int k = 0; k < curr.get_nz(); ++k)
                        prev(i, j, k) = curr(i, j, k);
        }
    }

    double compute_linear_fit_slope(const std::vector<double>& x, const std::vector<double>& y)
    {
        double x_mean = 0.0;
        double y_mean = 0.0;

        for (size_t i = 0; i < x.size(); ++i)
        {
            x_mean += x[i];
            y_mean += y[i];
        }

        x_mean /= static_cast<double>(x.size());
        y_mean /= static_cast<double>(y.size());

        double numerator   = 0.0;
        double denominator = 0.0;
        for (size_t i = 0; i < x.size(); ++i)
        {
            numerator += (x[i] - x_mean) * (y[i] - y_mean);
            denominator += (x[i] - x_mean) * (x[i] - x_mean);
        }

        return denominator > 0.0 ? numerator / denominator : 0.0;
    }

    double compute_l2_norm(const std::vector<double>& values)
    {
        double sum_sq = 0.0;
        for (double value : values)
            sum_sq += value * value;
        return std::sqrt(sum_sq);
    }

    double rectangular_duct_mean_coefficient(double width, double height, int max_odd_mode)
    {
        const double pi  = std::acos(-1.0);
        const double pi6 = std::pow(pi, 6);

        double coeff = 0.0;
        for (int m = 1; m <= max_odd_mode; m += 2)
        {
            const double m_val = static_cast<double>(m);
            for (int n = 1; n <= max_odd_mode; n += 2)
            {
                const double n_val        = static_cast<double>(n);
                const double lambda_no_pi = (m_val * m_val) / (width * width) + (n_val * n_val) / (height * height);
                const double denominator  = (m_val * m_val) * (n_val * n_val) * pi6 * lambda_no_pi;
                coeff += 64.0 / denominator;
            }
        }
        return coeff;
    }

    double rectangular_duct_velocity(double y,
                                     double z,
                                     double width,
                                     double height,
                                     double dynamic_viscosity,
                                     double dpdx,
                                     int    max_odd_mode)
    {
        const double pi  = std::acos(-1.0);
        const double pi4 = std::pow(pi, 4);

        double series = 0.0;
        for (int m = 1; m <= max_odd_mode; m += 2)
        {
            const double m_val  = static_cast<double>(m);
            const double sin_my = std::sin(m_val * pi * y / width);
            for (int n = 1; n <= max_odd_mode; n += 2)
            {
                const double n_val        = static_cast<double>(n);
                const double lambda_no_pi = (m_val * m_val) / (width * width) + (n_val * n_val) / (height * height);
                const double coeff        = 16.0 / (m_val * n_val * pi4 * lambda_no_pi);
                series += coeff * sin_my * std::sin(n_val * pi * z / height);
            }
        }

        return -(dpdx / dynamic_viscosity) * series;
    }

    double rectangular_duct_mean_velocity_at_z(double z,
                                               double width,
                                               double height,
                                               double dynamic_viscosity,
                                               double dpdx,
                                               int    max_odd_mode)
    {
        const double pi  = std::acos(-1.0);
        const double pi5 = std::pow(pi, 5);

        double series = 0.0;
        for (int m = 1; m <= max_odd_mode; m += 2)
        {
            const double m_val = static_cast<double>(m);
            for (int n = 1; n <= max_odd_mode; n += 2)
            {
                const double n_val        = static_cast<double>(n);
                const double lambda_no_pi = (m_val * m_val) / (width * width) + (n_val * n_val) / (height * height);
                const double coeff        = 32.0 / (m_val * m_val * n_val * pi5 * lambda_no_pi);
                series += coeff * std::sin(n_val * pi * z / height);
            }
        }

        return -(dpdx / dynamic_viscosity) * series;
    }
} // namespace

int main(int argc, char* argv[])
{
    if (argc < 2 || argc > 7)
    {
        std::cerr << "Error argument! Usage: program Re[double > 0] [nx] [ny] [nz] [max_steps] [output_dir]"
                  << std::endl;
        return 1;
    }

    const double channel_height = 1.0;
    const double alpha          = 0.5;

    const double lx1 = 20.0 * channel_height;
    const double ly1 = (1.0 / alpha) * channel_height; // width W = H / alpha = 2.0
    const double lz1 = channel_height;                 // height H = 1.0

    const double Re        = std::stod(argv[1]);
    const int    nx1       = (argc >= 3) ? std::stoi(argv[2]) : 128;
    const int    ny1       = (argc >= 4) ? std::stoi(argv[3]) : 32;
    const int    nz1       = (argc >= 5) ? std::stoi(argv[4]) : 32;
    const int    max_steps = (argc >= 6) ? std::stoi(argv[5]) : 20000;

    const double hx = lx1 / nx1;
    const double hy = ly1 / ny1;
    const double hz = lz1 / nz1;

    const double density           = 1e3;
    const double dynamic_viscosity = 1.01e-3;
    // Hydraulic diameter of rectangular duct W x H: D_h = 2*W*H / (W + H) = 2*H / (1 + alpha).
    const double hydrodynamic_diameter = 2.0 * ly1 * lz1 / (ly1 + lz1);
    const double inlet_velocity        = Re * dynamic_viscosity / (density * hydrodynamic_diameter);
    const double kinematic_viscosity   = dynamic_viscosity / density;
    const double channel_span          = ly1;
    const int    rectangular_series_max_odd = 99;
    const double rectangular_mean_coeff =
        rectangular_duct_mean_coefficient(channel_span, channel_height, rectangular_series_max_odd);
    const double dpdx_theory = -dynamic_viscosity * inlet_velocity / rectangular_mean_coeff;

    const double convection_dt = 0.5 * std::min({hx, hy, hz}) / std::max(std::abs(inlet_velocity), 1e-12);
    const double diffusion_dt =
        0.25 / (kinematic_viscosity * (1.0 / (hx * hx) + 1.0 / (hy * hy) + 1.0 / (hz * hz)));
    const double dt     = std::min(convection_dt, diffusion_dt);
    const double t_diff = (channel_height * channel_height) / std::max(kinematic_viscosity, 1e-14);

    Geometry3D geo;

    EnvironmentConfig& env_cfg = EnvironmentConfig::Get();
    env_cfg.showCurrentStep    = false;
    env_cfg.showGmresRes       = false;
    env_cfg.debugOutputDir     = (argc >= 7) ?
                                     std::string(argv[6]) :
                                     ("./result/straight_channel_pressure_drop_3d_rectangular_duct/Re" +
                                      std::to_string(static_cast<int>(Re)));

    TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
    time_cfg.dt                   = dt;
    time_cfg.num_iterations       = max_steps;
    time_cfg.corr_iter            = 1;

    PhysicsConfig& physics_cfg = PhysicsConfig::Get();
    physics_cfg.set_nu(kinematic_viscosity);

    Domain3DUniform A1(nx1, ny1, nz1, lx1, ly1, lz1, "A1");
    geo.add_domain(&A1);
    geo.axis(&A1, LocationType::XNegative);
    geo.axis(&A1, LocationType::YNegative);
    geo.axis(&A1, LocationType::ZNegative);

    Variable3D u("u"), v("v"), w("w"), p_ns("p_ns");
    u.set_geometry(geo);
    v.set_geometry(geo);
    w.set_geometry(geo);
    p_ns.set_geometry(geo);

    field3 u_A1;
    field3 v_A1;
    field3 w_A1;
    field3 p_ns_A1;

    u.set_x_face_center_field(&A1, u_A1);
    v.set_y_face_center_field(&A1, v_A1);
    w.set_z_face_center_field(&A1, w_A1);
    p_ns.set_center_field(&A1, p_ns_A1);

    std::cout << "mesh num = " << u_A1.get_size_n() << ", D_h = " << hydrodynamic_diameter
              << ", U_in = " << inlet_velocity << ", dt = " << dt << std::endl;

    auto set_dirichlet_zero = [](Variable3D& var, Domain3DUniform* d, LocationType loc) {
        var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
        var.set_boundary_value(d, loc, 0.0);
    };
    auto set_neumann_zero = [](Variable3D& var, Domain3DUniform* d, LocationType loc) {
        var.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
        var.set_boundary_value(d, loc, 0.0);
    };
    auto is_adjacented = [&](Domain3DUniform* d, LocationType loc) {
        return geo.adjacency.count(d) && geo.adjacency[d].count(loc);
    };

    std::vector<Domain3DUniform*> domains = {&A1};
    std::vector<LocationType>     dirs    = {LocationType::XNegative,
                                             LocationType::XPositive,
                                             LocationType::YNegative,
                                             LocationType::YPositive,
                                             LocationType::ZNegative,
                                             LocationType::ZPositive};

    for (auto* d : domains)
    {
        for (auto loc : dirs)
        {
            if (is_adjacented(d, loc))
                continue;
            set_dirichlet_zero(u, d, loc);
            set_dirichlet_zero(v, d, loc);
            set_dirichlet_zero(w, d, loc);
            set_neumann_zero(p_ns, d, loc);
        }
    }

    const auto calc_zero     = [](double, double, double) { return 0.0; };
    const auto calc_velocity = [&](double, double y, double z) {
        return rectangular_duct_velocity(
            y, z, channel_span, channel_height, dynamic_viscosity, dpdx_theory, rectangular_series_max_odd);
    };
    const auto calc_velocity_mean_at_z = [&](double z) {
        return rectangular_duct_mean_velocity_at_z(
            z, channel_span, channel_height, dynamic_viscosity, dpdx_theory, rectangular_series_max_odd);
    };

    // Fully-developed rectangular-duct inlet, Neumann velocity outlet, and p = 0 outlet gauge.
    // dpdx_theory is NEVER prescribed on pressure boundaries; physical pressure rho * p_ns / dt
    // must emerge purely from the viscous NS solve.
    u.set_boundary_type(&A1, LocationType::XNegative, PDEBoundaryType::Dirichlet);
    u.set_boundary_value(&A1, LocationType::XNegative, calc_velocity);
    v.set_boundary_type(&A1, LocationType::XNegative, PDEBoundaryType::Dirichlet);
    v.set_boundary_value(&A1, LocationType::XNegative, 0.0);
    w.set_boundary_type(&A1, LocationType::XNegative, PDEBoundaryType::Dirichlet);
    w.set_boundary_value(&A1, LocationType::XNegative, 0.0);

    u.set_boundary_type(&A1, LocationType::XPositive, PDEBoundaryType::Neumann);
    v.set_boundary_type(&A1, LocationType::XPositive, PDEBoundaryType::Neumann);
    w.set_boundary_type(&A1, LocationType::XPositive, PDEBoundaryType::Neumann);

    p_ns.set_buffer(calc_zero);
    p_ns.set_boundary_type(&A1, LocationType::XPositive, PDEBoundaryType::Dirichlet);
    p_ns.set_boundary_value(&A1, LocationType::XPositive, 0.0);
    p_ns.set_buffer_value(&A1, LocationType::XPositive, calc_zero);

    // Cold start from rest so both the interior rectangular-duct profile and pressure drop are computed.
    u_A1.clear(0.0);
    v_A1.clear(0.0);
    w_A1.clear(0.0);
    p_ns_A1.clear(0.0);

    ConcatPoissonSolver3D ns_p_solver(&p_ns);
    ConcatNSSolver3D      ns_solver(&u, &v, &w, &p_ns, &ns_p_solver);

    std::unordered_map<Domain3DUniform*, field3> prev_u, prev_v, prev_w;
    prev_u.emplace(&A1, field3(u_A1.get_nx(), u_A1.get_ny(), u_A1.get_nz(), "u_prev_A1"));
    prev_v.emplace(&A1, field3(v_A1.get_nx(), v_A1.get_ny(), v_A1.get_nz(), "v_prev_A1"));
    prev_w.emplace(&A1, field3(w_A1.get_nx(), w_A1.get_ny(), w_A1.get_nz(), "w_prev_A1"));
    update_prev_velocity(u, prev_u);
    update_prev_velocity(v, prev_v);
    update_prev_velocity(w, prev_w);

    const int    sample_every = 100;
    const double rate_tol     = 1.0e-3;
    double       u_res        = 0.0;
    double       v_res        = 0.0;
    double       w_res        = 0.0;
    double       dimless_rate = std::numeric_limits<double>::infinity();
    int          final_iter   = time_cfg.num_iterations;
    bool         steady       = false;
    bool         has_nan      = false;

    for (int iter = 1; iter <= time_cfg.num_iterations; ++iter)
    {
        ns_solver.solve();

        if (iter % sample_every == 0)
        {
            u_res = compute_velocity_residual(u, prev_u);
            v_res = compute_velocity_residual(v, prev_v);
            w_res = compute_velocity_residual(w, prev_w);
            update_prev_velocity(u, prev_u);
            update_prev_velocity(v, prev_v);
            update_prev_velocity(w, prev_w);

            dimless_rate = std::max({u_res, v_res, w_res}) * t_diff / (static_cast<double>(sample_every) * dt);

            if (iter % 500 == 0 || dimless_rate < rate_tol)
            {
                std::cout << "iter: " << iter << "/" << time_cfg.num_iterations << ", u_res = " << u_res
                          << ", v_res = " << v_res << ", w_res = " << w_res << ", dimless_rate = " << dimless_rate
                          << std::endl;
            }

            if (iter >= 2 * sample_every && dimless_rate < rate_tol)
            {
                final_iter = iter;
                steady     = true;
                break;
            }
        }

        if (!std::isfinite(u_A1(nx1 / 2, ny1 / 2, nz1 / 2)) || !std::isfinite(p_ns_A1(nx1 / 2, ny1 / 2, nz1 / 2)))
        {
            std::cerr << "Error: non-finite field detected at iter=" << iter << std::endl;
            final_iter = iter;
            has_nan    = true;
            break;
        }
    }

    // Physical pressure recovered directly from NS projection pressure: p_phys = rho * p_ns / dt.
    const double p_scale = density / dt;

    std::vector<double> x_profile;
    std::vector<double> p_profile;
    x_profile.reserve(nx1);
    p_profile.reserve(nx1);

    for (int i = 0; i < nx1; ++i)
    {
        x_profile.push_back((i + 0.5) * hx);
        p_profile.push_back(p_scale * p_ns_A1.mean_at_yz_plane(i));
    }

    const int i_start = std::max(2, nx1 / 4);
    const int i_end   = std::min(nx1 - 3, (3 * nx1) / 4);

    std::vector<double> x_fit;
    std::vector<double> p_fit;
    std::vector<double> p_theory_fit;
    std::vector<double> p_diff_fit;
    for (int i = i_start; i <= i_end; ++i)
    {
        x_fit.push_back(x_profile[i]);
        p_fit.push_back(p_profile[i]);
    }
    for (size_t idx = 0; idx < x_fit.size(); ++idx)
    {
        const double p_theory = p_fit.back() + dpdx_theory * (x_fit[idx] - x_fit.back());
        p_theory_fit.push_back(p_theory);
        p_diff_fit.push_back(p_fit[idx] - p_theory);
    }

    const double pressure_drop_theory    = -dpdx_theory * (x_fit.back() - x_fit.front());
    const double pressure_drop_numerical = p_fit.front() - p_fit.back();
    const double dpdx_numerical_fit      = compute_linear_fit_slope(x_fit, p_fit);
    const double pressure_profile_l2_rel =
        compute_l2_norm(p_diff_fit) / std::max(compute_l2_norm(p_theory_fit), 1e-14);
    const double pressure_drop_rel_err =
        std::abs(pressure_drop_numerical - pressure_drop_theory) / std::max(std::abs(pressure_drop_theory), 1e-14);
    const double dpdx_rel_err = std::abs(dpdx_numerical_fit - dpdx_theory) / std::max(std::abs(dpdx_theory), 1e-14);

    // Check 2D cross-section velocity profile at x = 0.5 * Lx against full rectangular-duct series.
    const int i_mid    = nx1 / 2;
    double    u_err_sq = 0.0;
    double    u_ref_sq = 0.0;
    for (int j = 0; j < ny1; ++j)
    {
        const double y = (j + 0.5) * hy;
        for (int k = 0; k < nz1; ++k)
        {
            const double z       = (k + 0.5) * hz;
            const double u_exact = calc_velocity(0.0, y, z);
            const double diff    = u_A1(i_mid, j, k) - u_exact;
            u_err_sq += diff * diff;
            u_ref_sq += u_exact * u_exact;
        }
    }
    const double u_section_l2_rel = std::sqrt(u_err_sq / std::max(u_ref_sq, 1e-14));

    std::vector<double> z_profile;
    std::vector<double> u_profile;
    std::vector<double> u_theory_profile;
    std::vector<double> u_diff_profile;
    z_profile.reserve(nz1);
    u_profile.reserve(nz1);
    u_theory_profile.reserve(nz1);
    u_diff_profile.reserve(nz1);

    for (int k = 0; k < nz1; ++k)
    {
        double u_sum = 0.0;
        for (int j = 0; j < ny1; ++j)
            u_sum += u_A1(i_mid, j, k);

        const double z        = (k + 0.5) * hz;
        const double u_mean   = u_sum / static_cast<double>(ny1);
        const double u_theory = calc_velocity_mean_at_z(z);
        z_profile.push_back(z);
        u_profile.push_back(u_mean);
        u_theory_profile.push_back(u_theory);
        u_diff_profile.push_back(u_mean - u_theory);
    }

    const double u_profile_l2_rel =
        compute_l2_norm(u_diff_profile) / std::max(compute_l2_norm(u_theory_profile), 1e-14);

    CSVHandler pressure_profile_file(env_cfg.debugOutputDir + "/pressure_profile");
    pressure_profile_file.stream << "x,p_mean,p_theory,p_diff\n";
    for (int i = 0; i < nx1; ++i)
    {
        const double p_theory = p_fit.back() + dpdx_theory * (x_profile[i] - x_fit.back());
        pressure_profile_file.stream << x_profile[i] << ',' << p_profile[i] << ',' << p_theory << ','
                                     << (p_profile[i] - p_theory) << '\n';
    }

    CSVHandler velocity_profile_file(env_cfg.debugOutputDir + "/velocity_profile_z");
    velocity_profile_file.stream << "z,u_mean,u_theory,u_diff\n";
    for (int k = 0; k < nz1; ++k)
    {
        velocity_profile_file.stream << z_profile[k] << ',' << u_profile[k] << ',' << u_theory_profile[k] << ','
                                     << u_diff_profile[k] << '\n';
    }

    CSVHandler summary_file(env_cfg.debugOutputDir + "/summary");
    summary_file.stream << "Re,nx,ny,nz,iterations,steady,D_h,dpdx_theory,dpdx_numerical_fit,dpdx_rel_err,"
                           "pressure_drop_theory,pressure_drop_numerical,pressure_drop_rel_err,"
                           "pressure_profile_l2_rel,u_profile_l2_rel,u_section_l2_rel\n";
    summary_file.stream << Re << ',' << nx1 << ',' << ny1 << ',' << nz1 << ',' << final_iter << ',' << (steady ? 1 : 0)
                        << ',' << hydrodynamic_diameter << ',' << dpdx_theory << ',' << dpdx_numerical_fit << ','
                        << dpdx_rel_err << ',' << pressure_drop_theory << ',' << pressure_drop_numerical << ','
                        << pressure_drop_rel_err << ',' << pressure_profile_l2_rel << ',' << u_profile_l2_rel << ','
                        << u_section_l2_rel << '\n';

    std::cout << std::setprecision(12) << "steady = " << steady << ", final_iter = " << final_iter << std::endl;
    std::cout << std::setprecision(12) << "dpdx_theory = " << dpdx_theory << std::endl;
    std::cout << std::setprecision(12) << "dpdx_numerical_fit = " << dpdx_numerical_fit << std::endl;
    std::cout << std::setprecision(12) << "dpdx_rel_err = " << dpdx_rel_err << std::endl;
    std::cout << std::setprecision(12) << "pressure_drop_theory = " << pressure_drop_theory << std::endl;
    std::cout << std::setprecision(12) << "pressure_drop_numerical = " << pressure_drop_numerical << std::endl;
    std::cout << std::setprecision(12) << "pressure_drop_rel_err = " << pressure_drop_rel_err << std::endl;
    std::cout << std::setprecision(12) << "pressure_profile_l2_rel = " << pressure_profile_l2_rel << std::endl;
    std::cout << std::setprecision(12) << "u_profile_l2_rel = " << u_profile_l2_rel << std::endl;
    std::cout << std::setprecision(12) << "u_section_l2_rel = " << u_section_l2_rel << std::endl;
    std::cout << "Finished" << std::endl;

    const bool pass = !has_nan && steady && dpdx_rel_err < 2.0e-2 && pressure_drop_rel_err < 2.0e-2 &&
                      u_profile_l2_rel < 2.0e-2 && u_section_l2_rel < 2.0e-2;
    return pass ? 0 : 2;
}
