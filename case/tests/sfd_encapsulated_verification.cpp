#include "base/config.h"
#include "base/domain/domain2d.h"
#include "base/domain/geometry2d.h"
#include "base/domain/variable2d.h"
#include "base/field/field2.h"
#include "base/location_boundary.h"
#include "io/csv_writer_2d.h"
#include "ns/ns_solver2d.h"
#include "ns/sfd_module_2d.h"
#include "pe/concat/concat_solver2d.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    std::string sci(double x)
    {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(4) << x;
        return oss.str();
    }

    struct ScopedDirCleanup
    {
        std::filesystem::path dir;
        ~ScopedDirCleanup()
        {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };

    void require(bool cond, const std::string& msg)
    {
        if (!cond)
            throw std::runtime_error("SFD verification FAILED: " + msg);
    }

    struct Cross5Fixture
    {
        Geometry2D                                    geometry;
        std::vector<std::unique_ptr<Domain2DUniform>> holders;
        std::vector<Domain2DUniform*>                 domains;
        Domain2DUniform*                              A1 = nullptr;
        Domain2DUniform*                              A2 = nullptr;
        Domain2DUniform*                              A3 = nullptr;
        Domain2DUniform*                              A4 = nullptr;
        Domain2DUniform*                              A5 = nullptr;

        Variable2D u_var{"u"};
        Variable2D v_var{"v"};
        Variable2D p_var{"p"};
        Variable2D phi_var{"phi"};
        Variable2D mu_var{"mu"};
        Variable2D tau_xx_var{"tau_xx"};
        Variable2D tau_yy_var{"tau_yy"};
        Variable2D tau_xy_var{"tau_xy"};

        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> u_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> v_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> p_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> phi_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> mu_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> tau_xx_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> tau_yy_fields;
        std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> tau_xy_fields;

        std::unique_ptr<ConcatPoissonSolver2D> p_solver;
        std::unique_ptr<ConcatNSSolver2D>      ns_solver;

        bool is_adjacent(Domain2DUniform* d, LocationType loc) const
        {
            const auto it = geometry.adjacency.find(d);
            return it != geometry.adjacency.end() && it->second.find(loc) != it->second.end();
        }

        static void set_dirichlet(Variable2D& var, Domain2DUniform* d, LocationType loc, double val)
        {
            var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
            var.set_boundary_value(d, loc, val);
        }

        static void set_neumann(Variable2D& var, Domain2DUniform* d, LocationType loc, double val = 0.0)
        {
            var.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
            var.set_boundary_value(d, loc, val);
        }

        void build(int    nx_inlet,
                   int    ny_outlet,
                   int    n_center,
                   double lx_inlet,
                   double ly_outlet,
                   bool   nonnewton,
                   bool   enable_mhd,
                   double gmres_tol = 1.0e-12)
        {
            auto add_dom = [&](int nx, int ny, double lx, double ly, const std::string& name) {
                holders.emplace_back(std::make_unique<Domain2DUniform>(nx, ny, lx, ly, name));
                domains.push_back(holders.back().get());
                return domains.back();
            };

            A1 = add_dom(nx_inlet, n_center, lx_inlet, 1.0, "A1");
            A2 = add_dom(n_center, n_center, 1.0, 1.0, "A2");
            A3 = add_dom(nx_inlet, n_center, lx_inlet, 1.0, "A3");
            A4 = add_dom(n_center, ny_outlet, 1.0, ly_outlet, "A4");
            A5 = add_dom(n_center, ny_outlet, 1.0, ly_outlet, "A5");

            geometry.connect(A2, LocationType::XNegative, A1);
            geometry.connect(A2, LocationType::XPositive, A3);
            geometry.connect(A2, LocationType::YNegative, A4);
            geometry.connect(A2, LocationType::YPositive, A5);
            geometry.axis(A2, LocationType::XNegative);
            geometry.axis(A2, LocationType::YNegative);
            geometry.check();
            geometry.solve_prepare();

            u_var.set_geometry(geometry);
            v_var.set_geometry(geometry);
            p_var.set_geometry(geometry);
            phi_var.set_geometry(geometry);
            mu_var.set_geometry(geometry);
            tau_xx_var.set_geometry(geometry);
            tau_yy_var.set_geometry(geometry);
            tau_xy_var.set_geometry(geometry);

            for (auto* d : domains)
            {
                u_fields[d]      = std::make_unique<field2>("u_" + d->name);
                v_fields[d]      = std::make_unique<field2>("v_" + d->name);
                p_fields[d]      = std::make_unique<field2>("p_" + d->name);
                phi_fields[d]    = std::make_unique<field2>("phi_" + d->name);
                mu_fields[d]     = std::make_unique<field2>("mu_" + d->name);
                tau_xx_fields[d] = std::make_unique<field2>("tau_xx_" + d->name);
                tau_yy_fields[d] = std::make_unique<field2>("tau_yy_" + d->name);
                tau_xy_fields[d] = std::make_unique<field2>("tau_xy_" + d->name);

                u_var.set_x_edge_field(d, *u_fields[d]);
                v_var.set_y_edge_field(d, *v_fields[d]);
                p_var.set_center_field(d, *p_fields[d]);
                phi_var.set_center_field(d, *phi_fields[d]);
                mu_var.set_corner_field(d, *mu_fields[d]);
                tau_xx_var.set_center_field(d, *tau_xx_fields[d]);
                tau_yy_var.set_center_field(d, *tau_yy_fields[d]);
                tau_xy_var.set_corner_field(d, *tau_xy_fields[d]);
            }

            mu_var.set_boundary_type(PDEBoundaryType::Neumann);
            tau_xy_var.set_boundary_type(PDEBoundaryType::Neumann);

            const std::array<LocationType, 4> locs = {
                LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
            for (auto* d : domains)
            {
                for (LocationType loc : locs)
                {
                    if (is_adjacent(d, loc))
                        continue;
                    set_dirichlet(u_var, d, loc, 0.0);
                    set_dirichlet(v_var, d, loc, 0.0);
                    set_neumann(p_var, d, loc, 0.0);
                    set_neumann(phi_var, d, loc, 0.0);
                }
            }

            // Opposing inlets on A1 (west) and A3 (east)
            set_dirichlet(u_var, A1, LocationType::XNegative, 1.0);
            set_dirichlet(v_var, A1, LocationType::XNegative, 0.0);
            set_dirichlet(u_var, A3, LocationType::XPositive, -1.0);
            set_dirichlet(v_var, A3, LocationType::XPositive, 0.0);

            // Outlets on A4 (south) and A5 (north)
            set_neumann(u_var, A4, LocationType::YNegative, 0.0);
            set_neumann(v_var, A4, LocationType::YNegative, 0.0);
            set_dirichlet(p_var, A4, LocationType::YNegative, 0.0);
            set_neumann(u_var, A5, LocationType::YPositive, 0.0);
            set_neumann(v_var, A5, LocationType::YPositive, 0.0);
            set_dirichlet(p_var, A5, LocationType::YPositive, 0.0);

            for (auto* d : domains)
            {
                u_fields[d]->clear(0.0);
                v_fields[d]->clear(0.0);
                p_fields[d]->clear(0.0);
                phi_fields[d]->clear(0.0);
                mu_fields[d]->clear(0.0);
                tau_xx_fields[d]->clear(0.0);
                tau_yy_fields[d]->clear(0.0);
                tau_xy_fields[d]->clear(0.0);
            }

            p_solver  = std::make_unique<ConcatPoissonSolver2D>(&p_var);
            ns_solver = std::make_unique<ConcatNSSolver2D>(&u_var, &v_var, &p_var, p_solver.get());
            ns_solver->p_solver->set_parameter(40, gmres_tol, 500);
            if (nonnewton)
                ns_solver->init_nonnewton(&mu_var, &tau_xx_var, &tau_yy_var, &tau_xy_var, enable_mhd ? &phi_var : nullptr);
            else if (enable_mhd)
                ns_solver->init_mhd(&phi_var);
        }

        double max_discrete_divergence(bool exclude_neumann_outlet_row = false) const
        {
            double max_div = 0.0;
            for (auto* d : domains)
            {
                const field2& u       = *u_fields.at(d);
                const field2& v       = *v_fields.at(d);
                const double* u_xpos  = u_var.buffer_map.at(d).at(LocationType::XPositive);
                const double* v_ypos  = v_var.buffer_map.at(d).at(LocationType::YPositive);
                const int     nx      = u.get_nx();
                const int     ny      = u.get_ny();
                const double  inv_hx  = 1.0 / d->hx;
                const double  inv_hy  = 1.0 / d->hy;
                const int     j_start = (exclude_neumann_outlet_row && d == A4) ? 1 : 0;
                const int     j_end   = (exclude_neumann_outlet_row && d == A5) ? (ny - 1) : ny;
                for (int i = 0; i < nx; ++i)
                {
                    for (int j = j_start; j < j_end; ++j)
                    {
                        const double u_r = (i + 1 < nx) ? u(i + 1, j) : u_xpos[j];
                        const double v_t = (j + 1 < ny) ? v(i, j + 1) : v_ypos[i];
                        const double div = (u_r - u(i, j)) * inv_hx + (v_t - v(i, j)) * inv_hy;
                        max_div          = std::max(max_div, std::abs(div));
                    }
                }
            }
            return max_div;
        }
    };

    void inject_vortex_kick(Cross5Fixture& f, double amplitude)
    {
        field2&      u        = *f.u_fields.at(f.A2);
        field2&      v        = *f.v_fields.at(f.A2);
        const int    nx       = u.get_nx();
        const int    ny       = u.get_ny();
        const double hx       = f.A2->hx;
        const double hy       = f.A2->hy;
        const double sigma_sq = 0.25 * 0.25;
        for (int i = 1; i < nx; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                const double x = i * hx - 0.60;
                const double y = (j + 0.5) * hy - 0.60;
                const double e = std::exp(-(x * x + y * y) / (2.0 * sigma_sq));
                u(i, j) += amplitude * (-y / sigma_sq) * e * 0.25;
            }
        }
        for (int i = 0; i < nx; ++i)
        {
            for (int j = 1; j < ny; ++j)
            {
                const double x = (i + 0.5) * hx - 0.60;
                const double y = j * hy - 0.60;
                const double e = std::exp(-(x * x + y * y) / (2.0 * sigma_sq));
                v(i, j) += amplitude * (x / sigma_sq) * e * 0.25;
            }
        }
    }

    double max_field_diff(const Cross5Fixture& a, const Cross5Fixture& b, bool check_u, bool check_v, bool check_p)
    {
        double m = 0.0;
        for (size_t k = 0; k < a.domains.size(); ++k)
        {
            auto* da = a.domains[k];
            auto* db = b.domains[k];
            if (check_u)
            {
                const field2& fa = *a.u_fields.at(da);
                const field2& fb = *b.u_fields.at(db);
                for (int idx = 0; idx < fa.get_size_n(); ++idx)
                    m = std::max(m, std::abs(fa.value[idx] - fb.value[idx]));
            }
            if (check_v)
            {
                const field2& fa = *a.v_fields.at(da);
                const field2& fb = *b.v_fields.at(db);
                for (int idx = 0; idx < fa.get_size_n(); ++idx)
                    m = std::max(m, std::abs(fa.value[idx] - fb.value[idx]));
            }
            if (check_p)
            {
                const field2& fa = *a.p_fields.at(da);
                const field2& fb = *b.p_fields.at(db);
                for (int idx = 0; idx < fa.get_size_n(); ++idx)
                    m = std::max(m, std::abs(fa.value[idx] - fb.value[idx]));
            }
        }
        return m;
    }

    double max_step_vel_update(const Cross5Fixture&                                           f,
                               const std::unordered_map<Domain2DUniform*, std::vector<double>>& prev_u,
                               const std::unordered_map<Domain2DUniform*, std::vector<double>>& prev_v)
    {
        double m = 0.0;
        for (auto* d : f.domains)
        {
            const field2& fu = *f.u_fields.at(d);
            const field2& fv = *f.v_fields.at(d);
            const auto&   pu = prev_u.at(d);
            const auto&   pv = prev_v.at(d);
            for (int idx = 0; idx < fu.get_size_n(); ++idx)
                m = std::max(m, std::abs(fu.value[idx] - pu[idx]));
            for (int idx = 0; idx < fv.get_size_n(); ++idx)
                m = std::max(m, std::abs(fv.value[idx] - pv[idx]));
        }
        return m;
    }

    void snapshot_velocity(const Cross5Fixture&                                     f,
                           std::unordered_map<Domain2DUniform*, std::vector<double>>& out_u,
                           std::unordered_map<Domain2DUniform*, std::vector<double>>& out_v)
    {
        for (auto* d : f.domains)
        {
            const field2& fu = *f.u_fields.at(d);
            const field2& fv = *f.v_fields.at(d);
            out_u[d].assign(fu.value, fu.value + fu.get_size_n());
            out_v[d].assign(fv.value, fv.value + fv.get_size_n());
        }
    }

    double compute_std(const std::vector<double>& xs)
    {
        if (xs.size() < 2)
            return 0.0;
        const double mean = std::accumulate(xs.begin(), xs.end(), 0.0) / static_cast<double>(xs.size());
        double       sq   = 0.0;
        for (double x : xs)
        {
            const double d = x - mean;
            sq += d * d;
        }
        return std::sqrt(sq / static_cast<double>(xs.size()));
    }

    void configure_nonnewton_mhd(double Re, double Ha, double n_index = 0.5, int model_type = 2)
    {
        EnvironmentConfig&   env_cfg     = EnvironmentConfig::Get();
        PhysicsConfig&       physics_cfg = PhysicsConfig::Get();
        TimeAdvancingConfig& time_cfg    = TimeAdvancingConfig::Get();

        env_cfg.showGmresRes    = false;
        env_cfg.showCurrentStep = false;
        time_cfg.corr_iter      = 1;

        const double mu_0      = 0.056;
        const double mu_inf    = 0.00345;
        const double a_exp     = 2.0;
        const double lam       = 3.313;
        const double gamma_ref = 100.0;
        const double mu_ref =
            mu_inf + (mu_0 - mu_inf) * std::pow(1.0 + std::pow(lam * gamma_ref, a_exp), (n_index - 1.0) / a_exp);

        physics_cfg.set_Re(Re);
        physics_cfg.set_nu(1.0 / Re);
        physics_cfg.set_model_type(model_type);
        physics_cfg.set_gamma_ref(gamma_ref);
        physics_cfg.set_viscosity_relax_alpha(1.0);
        if (model_type == 2)
            physics_cfg.set_carreau_dimensionless(mu_0, mu_inf, a_exp, lam, n_index, Re, mu_ref, true, mu_inf, mu_0);
        physics_cfg.set_enable_mhd(Ha > 0.0);
        physics_cfg.set_Ha(Ha);
        physics_cfg.set_magnetic_field(0.0, 1.0, 0.0);
    }

    // =========================================================================
    // T1: Analytical complex eigenmode, Routh-Hurwitz boundary, spectral radius,
    //     upper-chi instability, omega=0 non-stabilizability, fail-fast checks.
    // =========================================================================
    void test_t1_analytical_scalar_and_routh_hurwitz()
    {
        std::cout << "[T1] Analytical complex eigenmode & Routh-Hurwitz stability...\n";

        bool threw = false;
        try
        {
            SFDModule2D::validate_config(SFDConfig{true, 0.0, 1.0});
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        require(threw, "chi=0 when enabled must throw");

        threw = false;
        try
        {
            SFDModule2D::validate_config(SFDConfig{true, 0.5, -1.0});
        }
        catch (const std::invalid_argument&)
        {
            threw = true;
        }
        require(threw, "delta<0 when enabled must throw");

        SFDModule2D::validate_config(SFDConfig{false, 0.0, 0.0});

        const double               gamma  = 0.08;
        const double               omega  = 2.0;
        const std::complex<double> lambda(gamma, omega);
        const double               dt = 0.005;

        require(SFDModule2D::check_linear_stability(gamma, omega, 0.5, 1.5), "Expected stable (chi=0.5, delta=1.5)");
        const double rho_stable = SFDModule2D::compute_discrete_spectral_radius(lambda, 0.5, 1.5, dt);
        require(rho_stable < 1.0, "Expected discrete spectral radius < 1 inside stability island");

        std::complex<double> q(1.0, 0.0);
        std::complex<double> q_bar(1.0, 0.0);
        for (int step = 0; step < 30000; ++step)
            SFDModule2D::step_scalar_complex(q, q_bar, lambda, 0.5, 1.5, dt);
        require(std::abs(q) < 1.0e-11, "Stable SFD scalar mode did not decay below 1e-11");
        require(std::abs(q - q_bar) < 1.0e-11, "Stable SFD filter difference did not decay below 1e-11");

        require(!SFDModule2D::check_linear_stability(gamma, omega, 60.0, 1.5), "Expected unstable above upper chi limit");
        const double rho_hi_chi = SFDModule2D::compute_discrete_spectral_radius(lambda, 60.0, 1.5, dt);
        require(rho_hi_chi > 1.0, "Expected discrete rho > 1 above upper chi limit");

        require(!SFDModule2D::check_linear_stability(gamma, 0.0, 0.5, 1.5), "Real pitchfork mode must not be stabilized");
        const double rho_real =
            SFDModule2D::compute_discrete_spectral_radius(std::complex<double>(gamma, 0.0), 0.5, 1.5, dt);
        require(rho_real > 1.0, "Real pitchfork mode must have discrete rho > 1");

        double w_q = 0.0, w_bar = 0.0;
        SFDModule2D::compute_splitting_weights(0.5, 2.0, 1.0e-8, w_q, w_bar);
        require(std::abs(w_q - 0.5e-8) < 1.0e-15, "w_q lost precision for tiny dt");
        require(std::abs(w_bar - 0.5e-8) < 1.0e-15, "w_bar lost precision for tiny dt");

        std::cout << "  PASS (rho_stable=" << std::setprecision(8) << rho_stable << ", |q_end|=" << std::abs(q)
                  << ", rho_hi_chi=" << rho_hi_chi << ", rho_real=" << rho_real << ")\n";
    }

    // =========================================================================
    // T2: Strict bit-for-bit zero regression when SFD is disabled +
    //     fail-fast rejection of viscosity_relax_alpha < 1.0 with SFD.
    // =========================================================================
    void test_t2_zero_regression_and_fail_fast_guards()
    {
        std::cout << "[T2] Zero-regression bit-for-bit & viscosity_relax_alpha < 1.0 fail-fast...\n";

        struct CaseCfg
        {
            const char*  label;
            bool         nonnewton;
            bool         mhd;
            TimeScheme2D scheme;
            bool         ipc;
        };
        const std::array<CaseCfg, 4> configs = {{
            {"Newtonian FE+Chorin", false, false, TimeScheme2D::FE, false},
            {"Newtonian AB3_AB2+IPC", false, false, TimeScheme2D::AB3_AB2, true},
            {"NonNewton+MHD FE+Chorin", true, true, TimeScheme2D::FE, false},
            {"NonNewton+MHD AB3_AB2+IPC", true, true, TimeScheme2D::AB3_AB2, true},
        }};

        for (const auto& c : configs)
        {
            configure_nonnewton_mhd(40.0, c.mhd ? 10.0 : 0.0, 0.5, c.nonnewton ? 2 : 0);
            const double dt               = 0.002;
            TimeAdvancingConfig::Get().dt = dt;

            Cross5Fixture base_run;
            Cross5Fixture disabled_run;
            base_run.build(12, 12, 8, 1.5, 1.5, c.nonnewton, c.mhd);
            disabled_run.build(12, 12, 8, 1.5, 1.5, c.nonnewton, c.mhd);

            base_run.ns_solver->set_time_scheme(c.scheme);
            base_run.ns_solver->set_incremental_pressure(c.ipc);
            base_run.ns_solver->setTimeStep(dt);

            disabled_run.ns_solver->set_time_scheme(c.scheme);
            disabled_run.ns_solver->set_incremental_pressure(c.ipc);
            disabled_run.ns_solver->setTimeStep(dt);
            disabled_run.ns_solver->init_sfd(SFDConfig{false, 0.0, 0.0});
            require(!disabled_run.ns_solver->is_sfd_enabled(), "Disabled SFD reported enabled");

            for (int step = 0; step < 30; ++step)
            {
                if (c.nonnewton)
                {
                    base_run.ns_solver->solve_nonnewton();
                    disabled_run.ns_solver->solve_nonnewton();
                }
                else
                {
                    base_run.ns_solver->solve();
                    disabled_run.ns_solver->solve();
                }
            }

            const double diff = max_field_diff(base_run, disabled_run, true, true, true);
            require(diff == 0.0, std::string("Bit-for-bit mismatch in ") + c.label);
            std::cout << "  PASS " << c.label << ": max_diff=" << diff << "\n";
        }

        // Fail-fast guard: viscosity_relax_alpha < 1.0 with SFD must throw std::invalid_argument
        configure_nonnewton_mhd(40.0, 5.0, 0.5, 2);
        PhysicsConfig::Get().set_viscosity_relax_alpha(0.5);
        Cross5Fixture relax_guard;
        relax_guard.build(8, 8, 6, 1.0, 1.0, true, true);
        bool threw_init = false;
        try
        {
            relax_guard.ns_solver->init_sfd(SFDConfig{true, 1.0, 1.0});
        }
        catch (const std::invalid_argument&)
        {
            threw_init = true;
        }
        require(threw_init, "init_sfd must fail-fast when viscosity_relax_alpha < 1.0 on non-Newtonian model");

        // Also guard if viscosity_relax_alpha is lowered after init_sfd()
        PhysicsConfig::Get().set_viscosity_relax_alpha(1.0);
        relax_guard.ns_solver->init_sfd(SFDConfig{true, 1.0, 1.0});
        PhysicsConfig::Get().set_viscosity_relax_alpha(0.7);
        bool threw_step = false;
        try
        {
            relax_guard.ns_solver->solve_nonnewton();
        }
        catch (const std::invalid_argument&)
        {
            threw_step = true;
        }
        PhysicsConfig::Get().set_viscosity_relax_alpha(1.0);
        require(threw_step, "solve_nonnewton must fail-fast if viscosity_relax_alpha < 1.0 while SFD is enabled");
        std::cout << "  PASS viscosity_relax_alpha < 1.0 fail-fast guards (init & solve_nonnewton)\n";
    }

    // =========================================================================
    // T3: Multi-domain Carreau-Yasuda MHD sub-critical unbiased fixed point,
    //     div-free < 1e-12, high-chi guard, Liguori periodic sync, and
    //     exact CSV checkpoint/restart continuity.
    // =========================================================================
    void test_t3_subcritical_unbiased_reset_and_checkpoint()
    {
        std::cout << "[T3] Carreau-Yasuda MHD unbiased fixed point, high-chi, periodic reset & CSV restart...\n";

        configure_nonnewton_mhd(40.0, 10.0, 0.5, 2);
        const double dt               = 0.004;
        TimeAdvancingConfig::Get().dt = dt;

        Cross5Fixture dns_run;
        Cross5Fixture sfd_run;
        dns_run.build(16, 16, 8, 2.0, 2.0, true, true, 1.0e-13);
        sfd_run.build(16, 16, 8, 2.0, 2.0, true, true, 1.0e-13);

        dns_run.ns_solver->set_time_scheme(TimeScheme2D::AB3_AB2);
        dns_run.ns_solver->set_incremental_pressure(true);
        dns_run.ns_solver->setTimeStep(dt);

        const double chi_t3   = 1.5;
        const double delta_t3 = 0.8;
        sfd_run.ns_solver->set_time_scheme(TimeScheme2D::AB3_AB2);
        sfd_run.ns_solver->set_incremental_pressure(true);
        sfd_run.ns_solver->setTimeStep(dt);
        sfd_run.ns_solver->init_sfd(SFDConfig{true, chi_t3, delta_t3});

        std::unordered_map<Domain2DUniform*, std::vector<double>> prev_u_dns, prev_v_dns;
        std::unordered_map<Domain2DUniform*, std::vector<double>> prev_u_sfd, prev_v_sfd;
        snapshot_velocity(dns_run, prev_u_dns, prev_v_dns);
        snapshot_velocity(sfd_run, prev_u_sfd, prev_v_sfd);

        double dns_res                    = 1.0;
        double sfd_qdot_res               = 1.0;
        double sfd_eff_res                = 1.0;
        double max_div_sfd_early_interior = 0.0;
        double max_div_dns_early_full     = 0.0;
        double max_div_sfd_early_full     = 0.0;
        int    dns_steps                  = 0;
        int    sfd_steps                  = 0;

        for (int step = 1; step <= 12000; ++step)
        {
            if (dns_res >= 1.0e-10)
            {
                dns_run.ns_solver->solve_nonnewton();
                dns_res = max_step_vel_update(dns_run, prev_u_dns, prev_v_dns) / dt;
                snapshot_velocity(dns_run, prev_u_dns, prev_v_dns);
                dns_steps = step;
                if (step <= 5)
                    max_div_dns_early_full = std::max(max_div_dns_early_full, dns_run.max_discrete_divergence(false));
            }
            if (sfd_eff_res >= 1.0e-10 || !sfd_run.ns_solver->get_last_sfd_metrics().forcing_active)
            {
                sfd_run.ns_solver->solve_nonnewton();
                const SFDMetrics sm = sfd_run.ns_solver->get_last_sfd_metrics();
                if (step == 1)
                    require(sm.initialized && !sm.forcing_active, "Step 1 lazy-init must have forcing_active==false");
                else
                    require(sm.initialized && sm.forcing_active, "Step >= 2 must have forcing_active==true");

                sfd_qdot_res = max_step_vel_update(sfd_run, prev_u_sfd, prev_v_sfd) / dt;
                sfd_eff_res  = sfd_qdot_res + sm.forcing_linf;
                snapshot_velocity(sfd_run, prev_u_sfd, prev_v_sfd);
                sfd_steps = step;
                if (step <= 5)
                {
                    max_div_sfd_early_interior =
                        std::max(max_div_sfd_early_interior, sfd_run.max_discrete_divergence(true));
                    max_div_sfd_early_full = std::max(max_div_sfd_early_full, sfd_run.max_discrete_divergence(false));
                }
            }
            const SFDMetrics sm = sfd_run.ns_solver->get_last_sfd_metrics();
            if (dns_res < 1.0e-10 && sm.forcing_active && sfd_eff_res < 1.0e-10 &&
                std::max(1.0, chi_t3) * sm.diff_linf < 1.0e-10)
                break;
        }

        const double div_before_off = sfd_run.max_discrete_divergence(false);
        const double uv_diff        = max_field_diff(dns_run, sfd_run, true, true, false);
        const double p_diff         = max_field_diff(dns_run, sfd_run, false, false, true);
        const SFDMetrics sm_final   = sfd_run.ns_solver->get_last_sfd_metrics();

        require(dns_res < 1.0e-10, "Sub-critical DNS failed to converge");
        require(sm_final.forcing_active && sfd_eff_res < 1.0e-10 &&
                    std::max(1.0, chi_t3) * sm_final.diff_linf < 1.0e-10,
                "Sub-critical SFD failed to converge under dimensionally consistent dual criterion");
        require(max_div_sfd_early_interior < 1.0e-11, "Early cold-start SFD interior+seam cells violated div-free");
        require(max_div_sfd_early_full <= 1.05 * max_div_dns_early_full + 1.0e-12,
                "Early SFD full divergence exceeded unmodified DNS");
        require(div_before_off < 1.0e-12, "Final SFD state violated < 1e-12 divergence-free condition");
        require(uv_diff < 1.0e-10, "SFD converged to a biased velocity fixed point");
        require(p_diff < 1.0e-10, "SFD converged to a biased pressure fixed point");

        sfd_run.ns_solver->disable_sfd();
        snapshot_velocity(sfd_run, prev_u_sfd, prev_v_sfd);
        sfd_run.ns_solver->solve_nonnewton();
        const double off_res       = max_step_vel_update(sfd_run, prev_u_sfd, prev_v_sfd) / dt;
        const double div_after_off = sfd_run.max_discrete_divergence(false);
        require(off_res < sfd_eff_res + 1.0e-11 && off_res < 2.0e-10,
                "Unmodified NS step residual jumped after disabling SFD");
        require(div_after_off < 1.0e-12, "Post-disable divergence exceeded 1e-12");

        // Sub-check B: High-chi (chi=10) forcing_linf, Liguori sync_sfd_filter_to_current(),
        //              and exact CSV filter checkpoint/restart continuity (FE+IPC).
        const double chi_hi = 10.0;
        Cross5Fixture cont_run;
        Cross5Fixture ckpt_run;
        Cross5Fixture cold_rst_run;
        cont_run.build(12, 12, 6, 1.5, 1.5, true, true, 1.0e-13);
        ckpt_run.build(12, 12, 6, 1.5, 1.5, true, true, 1.0e-13);
        cold_rst_run.build(12, 12, 6, 1.5, 1.5, true, true, 1.0e-13);

        cont_run.ns_solver->set_time_scheme(TimeScheme2D::FE);
        cont_run.ns_solver->set_incremental_pressure(true);
        cont_run.ns_solver->setTimeStep(dt);
        cont_run.ns_solver->init_sfd(SFDConfig{true, chi_hi, 0.5});

        for (int step = 1; step <= 40; ++step)
        {
            cont_run.ns_solver->solve_nonnewton();
            if (step == 20)
            {
                // Exercise Liguori (2021) periodic sync: next step MUST apply damping immediately!
                cont_run.ns_solver->sync_sfd_filter_to_current();
                require(!cont_run.ns_solver->get_last_sfd_metrics().forcing_active,
                        "sync_sfd_filter_to_current must clear forcing_active until next apply");
            }
            else if (step == 21)
            {
                const SFDMetrics m21 = cont_run.ns_solver->get_last_sfd_metrics();
                require(m21.forcing_active && m21.diff_linf > 0.0,
                        "Step right after sync_sfd_filter_to_current must immediately apply SFD damping");
                require(std::abs(m21.forcing_linf - chi_hi * m21.diff_linf) < 1.0e-14,
                        "forcing_linf must equal chi * diff_linf");
            }
        }

        // Persist state & SFD filter at step 40 inside build-local tmp directory with RAII cleanup
        const std::filesystem::path ckpt_dir =
            std::filesystem::current_path() / "tmp" / "sfd_ctest_ckpt_40";
        std::filesystem::create_directories(ckpt_dir);
        ScopedDirCleanup ckpt_cleanup{ckpt_dir};
        const std::string dir_str = ckpt_dir.string();
        require(IO::write_csv(cont_run.u_var, dir_str + "/u_40"), "write u_40 failed");
        require(IO::write_csv(cont_run.v_var, dir_str + "/v_40"), "write v_40 failed");
        require(IO::write_csv(cont_run.p_var, dir_str + "/p_40"), "write p_40 failed");
        require(cont_run.ns_solver->write_sfd_filter_csv(dir_str, "40"), "write_sfd_filter_csv failed");

        auto load_base_state = [&](Cross5Fixture& dst) {
            require(IO::read_csv(dst.u_var, dir_str + "/u_40"), "read u_40 failed");
            require(IO::read_csv(dst.v_var, dir_str + "/v_40"), "read v_40 failed");
            require(IO::read_csv(dst.p_var, dir_str + "/p_40"), "read p_40 failed");
            dst.ns_solver->set_time_scheme(TimeScheme2D::FE);
            dst.ns_solver->set_incremental_pressure(true);
            dst.ns_solver->setTimeStep(dt);
            dst.ns_solver->init_physical_pressure_from_p_var(1.0);
            dst.ns_solver->phys_boundary_update();
            dst.ns_solver->nondiag_shared_boundary_update();
            dst.ns_solver->diag_shared_boundary_update();
            dst.ns_solver->init_sfd(SFDConfig{true, chi_hi, 0.5});
        };

        load_base_state(ckpt_run);
        require(ckpt_run.ns_solver->read_sfd_filter_csv(dir_str, "40"), "read_sfd_filter_csv failed");

        load_base_state(cold_rst_run);
        // Deliberately do NOT load filter on cold_rst_run to verify phase loss vs persisted filter

        for (int step = 0; step < 25; ++step)
        {
            cont_run.ns_solver->solve_nonnewton();
            ckpt_run.ns_solver->solve_nonnewton();
            cold_rst_run.ns_solver->solve_nonnewton();
        }
        const double ckpt_cont_diff = max_field_diff(cont_run, ckpt_run, true, true, true);
        const double cold_cont_diff = max_field_diff(cont_run, cold_rst_run, true, true, false);

        require(ckpt_cont_diff < 1.0e-12,
                "Persisted SFD filter restart broke continuity (diff=" + sci(ckpt_cont_diff) + ")");
        require(cold_cont_diff > 1.0e-5,
                "Cold filter restart unexpectedly matched persisted filter (test not sensitive)");

        std::cout << "  PASS (dns_steps=" << dns_steps << ", sfd_steps=" << sfd_steps
                  << ", div_before=" << div_before_off << ", div_after=" << div_after_off
                  << ", uv_diff=" << uv_diff << ", p_diff=" << p_diff << ", off_res=" << off_res
                  << ", ckpt_diff=" << ckpt_cont_diff << ", cold_phase_loss=" << cold_cont_diff << ")\n";
    }

    // =========================================================================
    // T4: TRUE Supercritical Unsteady 5-Domain MHD Cross-Slot Hopf Closed-Loop
    //     (Re=750, Ha=5, h=0.0625, lx=1.5, ly=2.0, AB3_AB2+IPC, chi=1.5 > 1.0):
    //     (1) Bare DNS fails to converge (sustained Hopf limit cycle);
    //     (2) SFD + mid-transient periodic reset converges to dual residual < 1e-9
    //         and full-domain div < 1e-12;
    //     (3) In-process disable_sfd(): zero residual jump on unmodified NS step 1
    //         and post-disable full-domain div < 1e-12;
    //     (4) Unmodified NS free evolution with tiny 1e-5 kick re-grows > 20x,
    //         proving SFD stabilized a genuine unstable equilibrium.
    // =========================================================================
    void test_t4_supercritical_hopf_physical_closed_loop()
    {
        const auto t_start = std::chrono::steady_clock::now();
        std::cout << "[T4] TRUE Supercritical MHD Cross-Slot Hopf closed-loop (Re=750, Ha=5, chi=1.5)...\n";

        configure_nonnewton_mhd(750.0, 5.0, 0.5, 0);
        const double dt               = 0.0125; // dt_factor = 0.2 on h = 0.0625
        TimeAdvancingConfig::Get().dt = dt;

        auto sample_probe_u = [](const Cross5Fixture& f) -> double {
            const field2& uA2 = *f.u_fields.at(f.A2);
            return uA2(uA2.get_nx() / 2, uA2.get_ny() - 1);
        };

        // ---------------------------------------------------------------------
        // Phase 4.1: Bare DNS (SFD OFF) must exhibit sustained supercritical
        //            limit-cycle oscillation and NOT converge.
        // ---------------------------------------------------------------------
        Cross5Fixture dns_run;
        dns_run.build(24, 32, 16, 1.5, 2.0, false, true, 1.0e-13);
        dns_run.ns_solver->set_time_scheme(TimeScheme2D::AB3_AB2);
        dns_run.ns_solver->set_incremental_pressure(true);
        dns_run.ns_solver->setTimeStep(dt);
        inject_vortex_kick(dns_run, 2.0e-2);
        dns_run.ns_solver->phys_boundary_update();
        dns_run.ns_solver->nondiag_shared_boundary_update();
        dns_run.ns_solver->diag_shared_boundary_update();

        std::unordered_map<Domain2DUniform*, std::vector<double>> prev_u_dns, prev_v_dns;
        snapshot_velocity(dns_run, prev_u_dns, prev_v_dns);
        std::vector<double> dns_tail_probe;
        double              dns_tail_max_res = 0.0;
        const int           dns_total_steps  = 4000; // T = 50.0
        for (int step = 1; step <= dns_total_steps; ++step)
        {
            dns_run.ns_solver->solve();
            if (step > 2000)
            {
                if (step % 10 == 0)
                    dns_tail_probe.push_back(sample_probe_u(dns_run));
                if (step >= dns_total_steps - 200)
                    dns_tail_max_res = std::max(dns_tail_max_res, max_step_vel_update(dns_run, prev_u_dns, prev_v_dns) / dt);
            }
            if (step >= dns_total_steps - 201)
                snapshot_velocity(dns_run, prev_u_dns, prev_v_dns);
        }
        const double dns_tail_std = compute_std(dns_tail_probe);
        require(dns_tail_std > 1.0e-2 && dns_tail_max_res > 1.0e-1,
                "Phase 4.1 failed: bare DNS did not sustain supercritical oscillation (std=" +
                    std::to_string(dns_tail_std) + ", max_res=" + std::to_string(dns_tail_max_res) + ")");

        // ---------------------------------------------------------------------
        // Phase 4.2: Identical supercritical case with SFD ON (chi=1.5 > 1.0,
        //            delta=1.2) + mid-transient periodic reset at step 400.
        // ---------------------------------------------------------------------
        const double chi_t4   = 1.5;
        const double delta_t4 = 1.2;
        const double tol_t4   = 2.0e-10;

        Cross5Fixture sfd_run;
        sfd_run.build(24, 32, 16, 1.5, 2.0, false, true, 1.0e-13);
        sfd_run.ns_solver->set_time_scheme(TimeScheme2D::AB3_AB2);
        sfd_run.ns_solver->set_incremental_pressure(true);
        sfd_run.ns_solver->setTimeStep(dt);
        sfd_run.ns_solver->init_sfd(SFDConfig{true, chi_t4, delta_t4});
        inject_vortex_kick(sfd_run, 2.0e-2);
        sfd_run.ns_solver->phys_boundary_update();
        sfd_run.ns_solver->nondiag_shared_boundary_update();
        sfd_run.ns_solver->diag_shared_boundary_update();

        std::unordered_map<Domain2DUniform*, std::vector<double>> prev_u_sfd, prev_v_sfd;
        snapshot_velocity(sfd_run, prev_u_sfd, prev_v_sfd);

        int    sfd_steps      = 0;
        int    hits           = 0;
        double last_qdot_res  = 1.0;
        double last_eff_res   = 1.0;
        double last_sfd_diff  = 1.0;
        double last_sfd_force = 1.0;
        for (int step = 1; step <= 32000; ++step)
        {
            sfd_run.ns_solver->solve();
            const SFDMetrics sm = sfd_run.ns_solver->get_last_sfd_metrics();
            last_qdot_res       = max_step_vel_update(sfd_run, prev_u_sfd, prev_v_sfd) / dt;
            last_sfd_diff       = sm.diff_linf;
            last_sfd_force      = sm.forcing_linf;
            last_eff_res        = last_qdot_res + last_sfd_force;
            snapshot_velocity(sfd_run, prev_u_sfd, prev_v_sfd);
            sfd_steps = step;

            if (step == 400)
            {
                // Exercise Liguori (2021) periodic reset mid-transient
                sfd_run.ns_solver->sync_sfd_filter_to_current();
                hits = 0;
                continue;
            }

            if (step >= 500 && sm.forcing_active && last_eff_res < tol_t4 &&
                std::max(1.0, chi_t4) * last_sfd_diff < tol_t4)
                ++hits;
            else
                hits = 0;

            if (hits >= 5)
                break;
        }

        const double div_before_off = sfd_run.max_discrete_divergence(false);
        require(hits >= 5 && last_eff_res < tol_t4 && std::max(1.0, chi_t4) * last_sfd_diff < tol_t4,
                "Phase 4.2 failed: SFD did not converge supercritical flow (eff_res=" + sci(last_eff_res) +
                    ", sfd_diff=" + sci(last_sfd_diff) + ")");
        require(div_before_off < 1.0e-12,
                "Phase 4.2 failed: full-domain divergence before disable_sfd exceeded 1e-12 (" + sci(div_before_off) +
                    ")");

        // ---------------------------------------------------------------------
        // Phase 4.3: In-process disable_sfd() -> verify unmodified NS step 1..5
        //            has ZERO residual jump and full-domain div STILL < 1e-12.
        // ---------------------------------------------------------------------
        sfd_run.ns_solver->disable_sfd();
        require(!sfd_run.ns_solver->is_sfd_enabled(), "disable_sfd() failed to turn off SFD");

        double off_res_step1 = 0.0;
        double off_res_step5 = 0.0;
        for (int k = 1; k <= 5; ++k)
        {
            snapshot_velocity(sfd_run, prev_u_sfd, prev_v_sfd);
            sfd_run.ns_solver->solve();
            const double r = max_step_vel_update(sfd_run, prev_u_sfd, prev_v_sfd) / dt;
            if (k == 1)
                off_res_step1 = r;
            if (k == 5)
                off_res_step5 = r;
        }
        const double div_after_off = sfd_run.max_discrete_divergence(false);
        require(off_res_step1 <= last_eff_res + 1.0e-10 && off_res_step1 < 2.0e-9,
                "Phase 4.3 failed: unmodified NS step-1 residual jumped after disable_sfd() (off_res1=" +
                    sci(off_res_step1) + ", bound=" + sci(last_eff_res) + ")");
        require(off_res_step5 < 5.0e-9,
                "Phase 4.3 failed: unmodified NS step-5 residual drifted (" + sci(off_res_step5) + ")");
        require(div_after_off < 1.0e-12,
                "Phase 4.3 failed: full-domain divergence after disable_sfd exceeded 1e-12 (" + sci(div_after_off) +
                    ")");

        // ---------------------------------------------------------------------
        // Phase 4.4: Continue unmodified NS with tiny 1e-5 kick -> verify
        //            instability re-grows > 20x back toward oscillation!
        // ---------------------------------------------------------------------
        inject_vortex_kick(sfd_run, 1.0e-5);
        sfd_run.ns_solver->phys_boundary_update();
        sfd_run.ns_solver->nondiag_shared_boundary_update();
        sfd_run.ns_solver->diag_shared_boundary_update();

        std::vector<double> regrow_early;
        std::vector<double> regrow_late;
        for (int step = 1; step <= 5600; ++step) // T = 70.0
        {
            sfd_run.ns_solver->solve();
            if (step % 10 == 0)
            {
                const double t = step * dt;
                const double u = sample_probe_u(sfd_run);
                if (t >= 2.0 && t <= 15.0)
                    regrow_early.push_back(u);
                else if (t >= 45.0 && t <= 70.0)
                    regrow_late.push_back(u);
            }
        }
        const double std_early    = compute_std(regrow_early);
        const double std_late     = compute_std(regrow_late);
        const double regrow_ratio = std_late / std::max(std_early, 1.0e-15);
        require(std_late > 2.0e-3 && regrow_ratio > 20.0,
                "Phase 4.4 failed: stabilized equilibrium did not re-grow after disable_sfd() (early=" +
                    std::to_string(std_early) + ", late=" + std::to_string(std_late) + ", ratio=" +
                    std::to_string(regrow_ratio) + ")");

        const double wall_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "  PASS (wall=" << std::fixed << std::setprecision(2) << wall_s << "s" << std::scientific
                  << ", dns_std=" << dns_tail_std << ", dns_res=" << dns_tail_max_res
                  << ", sfd_steps=" << sfd_steps << ", eff_res=" << last_eff_res
                  << ", div_pre=" << div_before_off << ", div_post=" << div_after_off
                  << ", off_res1=" << off_res_step1 << ", off_res5=" << off_res_step5
                  << ", regrow=" << std_early << "->" << std_late << " [" << std::fixed << std::setprecision(1)
                  << regrow_ratio << "x])\n";
    }
} // namespace

int main()
{
    try
    {
        test_t1_analytical_scalar_and_routh_hurwitz();
        test_t2_zero_regression_and_fail_fast_guards();
        test_t3_subcritical_unbiased_reset_and_checkpoint();
        test_t4_supercritical_hopf_physical_closed_loop();
        std::cout << "ALL SFD ENCAPSULATED VERIFICATION TESTS PASSED.\n";
        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 1;
    }
}
