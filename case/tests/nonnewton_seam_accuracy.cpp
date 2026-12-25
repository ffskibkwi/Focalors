#include "base/config.h"
#include "base/domain/domain2d.h"
#include "base/domain/geometry2d.h"
#include "base/domain/variable2d.h"
#include "base/field/field2.h"
#include "base/location_boundary.h"
#include "ns/nonnewton_output2d.h"
#include "ns/ns_solver2d.h"
#include "pe/concat/concat_solver2d.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    constexpr double kPi = 3.141592653589793238462643383279502884;

    // Shared Carreau-Yasuda dimensionless parameters matching the cross-slot study.
    struct CarreauParams
    {
        double Re                          = 20.0;
        double mu_0                        = 0.056;
        double mu_inf                      = 0.00345;
        double lambda                      = 3.313;
        double a                           = 2.0;
        double n                           = 0.3568;
        double mu_ref                      = 0.00596;
        double gamma_ref                   = 1.0;
        bool   use_dimensionless_viscosity = true;
    };

    double exact_carreau_mu(double gamma_dot, const CarreauParams& p)
    {
        const double gamma_use = p.use_dimensionless_viscosity ? gamma_dot * p.gamma_ref : gamma_dot;
        double       mu_val =
            p.mu_inf + (p.mu_0 - p.mu_inf) * std::pow(1.0 + std::pow(p.lambda * gamma_use, p.a), (p.n - 1.0) / p.a);
        mu_val = std::max(p.mu_inf, std::min(mu_val, p.mu_0));
        if (p.use_dimensionless_viscosity)
            mu_val /= (p.mu_ref * p.Re);
        return mu_val;
    }

    void configure_physics(const CarreauParams& p, bool enable_mhd, double Ha, double Bx, double By, double Bz)
    {
        EnvironmentConfig& env_cfg     = EnvironmentConfig::Get();
        PhysicsConfig&     physics_cfg = PhysicsConfig::Get();

        env_cfg.showGmresRes    = false;
        env_cfg.showCurrentStep = false;

        physics_cfg.set_Re(p.Re);
        physics_cfg.set_model_type(2);
        physics_cfg.set_gamma_ref(p.gamma_ref);
        physics_cfg.set_viscosity_relax_alpha(1.0);
        physics_cfg.set_carreau_dimensionless(p.mu_0,
                                              p.mu_inf,
                                              p.a,
                                              p.lambda,
                                              p.n,
                                              p.Re,
                                              p.mu_ref,
                                              p.use_dimensionless_viscosity,
                                              p.mu_inf,
                                              p.mu_0);
        physics_cfg.set_enable_mhd(enable_mhd);
        physics_cfg.set_Ha(enable_mhd ? Ha : 0.0);
        physics_cfg.set_magnetic_field(Bx, By, Bz);
    }

    // =========================================================================
    // Analytical field 1: Smooth divergence-free field on [0, 1]^2
    // Normal velocity is 0 on all 4 outer walls; tangential velocity & 3rd
    // derivatives (u_xxx, v_yyy) are non-zero on interior seams AND seam walls.
    // =========================================================================
    struct SquareField
    {
        static double u(double x, double y)
        {
            const double sx  = std::sin(kPi * x);
            const double sy  = std::sin(kPi * y);
            const double cy  = std::cos(kPi * y);
            const double s2x = std::sin(2.0 * kPi * x);
            const double c2y = std::cos(2.0 * kPi * y);
            const double lin = 1.0 + 0.4 * x + 0.35 * y;
            return sx * (kPi * cy * lin + 0.35 * sy) + 0.15 * kPi * s2x * cy - 0.24 * kPi * sx * c2y;
        }

        static double v(double x, double y)
        {
            const double sx  = std::sin(kPi * x);
            const double cx  = std::cos(kPi * x);
            const double sy  = std::sin(kPi * y);
            const double c2x = std::cos(2.0 * kPi * x);
            const double s2y = std::sin(2.0 * kPi * y);
            const double lin = 1.0 + 0.4 * x + 0.35 * y;
            return -sy * (kPi * cx * lin + 0.4 * sx) - 0.30 * kPi * c2x * sy + 0.12 * kPi * cx * s2y;
        }

        static double du_dx(double x, double y)
        {
            const double sx  = std::sin(kPi * x);
            const double cx  = std::cos(kPi * x);
            const double sy  = std::sin(kPi * y);
            const double cy  = std::cos(kPi * y);
            const double c2x = std::cos(2.0 * kPi * x);
            const double c2y = std::cos(2.0 * kPi * y);
            const double lin = 1.0 + 0.4 * x + 0.35 * y;
            return kPi * cx * (kPi * cy * lin + 0.35 * sy) + 0.4 * kPi * sx * cy + 0.30 * kPi * kPi * c2x * cy -
                   0.24 * kPi * kPi * cx * c2y;
        }

        static double du_dy(double x, double y)
        {
            const double sx  = std::sin(kPi * x);
            const double sy  = std::sin(kPi * y);
            const double cy  = std::cos(kPi * y);
            const double s2x = std::sin(2.0 * kPi * x);
            const double s2y = std::sin(2.0 * kPi * y);
            const double lin = 1.0 + 0.4 * x + 0.35 * y;
            return sx * (-kPi * kPi * sy * lin + 0.70 * kPi * cy) - 0.15 * kPi * kPi * s2x * sy +
                   0.48 * kPi * kPi * sx * s2y;
        }

        static double dv_dx(double x, double y)
        {
            const double sx  = std::sin(kPi * x);
            const double cx  = std::cos(kPi * x);
            const double sy  = std::sin(kPi * y);
            const double s2x = std::sin(2.0 * kPi * x);
            const double s2y = std::sin(2.0 * kPi * y);
            const double lin = 1.0 + 0.4 * x + 0.35 * y;
            return -sy * (-kPi * kPi * sx * lin + 0.80 * kPi * cx) + 0.60 * kPi * kPi * s2x * sy -
                   0.12 * kPi * kPi * sx * s2y;
        }

        static double dv_dy(double x, double y) { return -du_dx(x, y); }

        static double gamma_dot(double x, double y)
        {
            const double ux = du_dx(x, y);
            const double uy = du_dy(x, y);
            const double vx = dv_dx(x, y);
            const double vy = dv_dy(x, y);
            return std::sqrt(2.0 * (ux * ux + vy * vy) + (uy + vx) * (uy + vx));
        }
    };

    // =========================================================================
    // Analytical field 2: General smooth non-symmetric div-free field for
    // 5-domain cross-slot [-1, 2] x [-1, 2] with non-zero u_xxx and v_yyy
    // across all 4 seams (x=0, x=1, y=0, y=1).
    // =========================================================================
    struct CrossGeneralField
    {
        static double u(double x, double y)
        {
            const double a = 1.3 * x + 0.4;
            const double b = 1.1 * y - 0.3;
            const double g = 2.1 * x - 0.7 * y;
            return -0.55 * std::sin(a) * std::sin(b) + 0.105 * std::sin(g) + 0.08 * x * x * x - 0.18 * x * y * y;
        }

        static double v(double x, double y)
        {
            const double a = 1.3 * x + 0.4;
            const double b = 1.1 * y - 0.3;
            const double g = 2.1 * x - 0.7 * y;
            return -0.65 * std::cos(a) * std::cos(b) + 0.315 * std::sin(g) - 0.24 * x * x * y + 0.06 * y * y * y;
        }

        static double du_dx(double x, double y)
        {
            const double a = 1.3 * x + 0.4;
            const double b = 1.1 * y - 0.3;
            const double g = 2.1 * x - 0.7 * y;
            return -0.715 * std::cos(a) * std::sin(b) + 0.2205 * std::cos(g) + 0.24 * x * x - 0.18 * y * y;
        }

        static double du_dy(double x, double y)
        {
            const double a = 1.3 * x + 0.4;
            const double b = 1.1 * y - 0.3;
            const double g = 2.1 * x - 0.7 * y;
            return -0.605 * std::sin(a) * std::cos(b) - 0.0735 * std::cos(g) - 0.36 * x * y;
        }

        static double dv_dx(double x, double y)
        {
            const double a = 1.3 * x + 0.4;
            const double b = 1.1 * y - 0.3;
            const double g = 2.1 * x - 0.7 * y;
            return 0.845 * std::sin(a) * std::cos(b) + 0.6615 * std::cos(g) - 0.48 * x * y;
        }

        static double dv_dy(double x, double y) { return -du_dx(x, y); }

        static double gamma_dot(double x, double y)
        {
            const double ux = du_dx(x, y);
            const double uy = du_dy(x, y);
            const double vx = dv_dx(x, y);
            const double vy = dv_dy(x, y);
            return std::sqrt(2.0 * (ux * ux + vy * vy) + (uy + vx) * (uy + vx));
        }
    };

    // =========================================================================
    // Analytical field 3: Strictly 4-way symmetric field centered at (0.5, 0.5)
    // u(-X, Y) = -u(X, Y), u(X, -Y) =  u(X, Y)
    // v(-X, Y) =  v(X, Y), v(X, -Y) = -v(X, Y)
    // =========================================================================
    struct CrossSymmetricField
    {
        static double u(double x, double y)
        {
            const double X = x - 0.5;
            const double Y = y - 0.5;
            return -X * (1.0 + 0.3 * X * X + 0.25 * Y * Y) * std::cos(0.7 * Y);
        }

        static double v(double x, double y)
        {
            const double X = x - 0.5;
            const double Y = y - 0.5;
            return Y * (1.0 + 0.3 * Y * Y + 0.25 * X * X) * std::cos(0.7 * X);
        }
    };

    // =========================================================================
    // Reusable multi-domain state harness (public API only)
    // =========================================================================
    struct MultiDomainHarness
    {
        Geometry2D                                    geometry;
        std::vector<std::unique_ptr<Domain2DUniform>> holders;
        std::vector<Domain2DUniform*>                 domains;

        Variable2D u_var;
        Variable2D v_var;
        Variable2D p_var;
        Variable2D phi_var;
        Variable2D mu_var;
        Variable2D tau_xx_var;
        Variable2D tau_yy_var;
        Variable2D tau_xy_var;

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

        MultiDomainHarness()
            : u_var("u")
            , v_var("v")
            , p_var("p")
            , phi_var("phi")
            , mu_var("mu")
            , tau_xx_var("tau_xx")
            , tau_yy_var("tau_yy")
            , tau_xy_var("tau_xy")
        {}

        Domain2DUniform* add_domain(int nx, int ny, double lx, double ly, const std::string& name)
        {
            holders.emplace_back(new Domain2DUniform(nx, ny, lx, ly, name));
            domains.push_back(holders.back().get());
            return domains.back();
        }

        void finalize_geometry_and_fields()
        {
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
                u_fields[d].reset(new field2("u_" + d->name));
                v_fields[d].reset(new field2("v_" + d->name));
                p_fields[d].reset(new field2("p_" + d->name));
                phi_fields[d].reset(new field2("phi_" + d->name));
                mu_fields[d].reset(new field2("mu_" + d->name));
                tau_xx_fields[d].reset(new field2("tau_xx_" + d->name));
                tau_yy_fields[d].reset(new field2("tau_yy_" + d->name));
                tau_xy_fields[d].reset(new field2("tau_xy_" + d->name));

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
        }

        bool is_adjacent(Domain2DUniform* d, LocationType loc) const
        {
            const auto it = geometry.adjacency.find(d);
            return it != geometry.adjacency.end() && it->second.find(loc) != it->second.end();
        }

        void init_solvers(bool enable_mhd, double gmres_tol = 1.0e-14)
        {
            p_solver.reset(new ConcatPoissonSolver2D(&p_var));
            ns_solver.reset(new ConcatNSSolver2D(&u_var, &v_var, &p_var, p_solver.get()));
            ns_solver->p_solver->set_parameter(80, gmres_tol, 2000);
            ns_solver->init_nonnewton(&mu_var, &tau_xx_var, &tau_yy_var, &tau_xy_var, enable_mhd ? &phi_var : nullptr);
        }

        void clear_all(double mu_init = 0.0)
        {
            for (auto* d : domains)
            {
                u_fields[d]->clear(0.0);
                v_fields[d]->clear(0.0);
                p_fields[d]->clear(0.0);
                phi_fields[d]->clear(0.0);
                mu_fields[d]->clear(mu_init);
                tau_xx_fields[d]->clear(0.0);
                tau_yy_fields[d]->clear(0.0);
                tau_xy_fields[d]->clear(0.0);
            }
        }

        template <typename UFunc, typename VFunc>
        void populate_velocity(UFunc uf, VFunc vf, double x_shift = 0.0, double y_shift = 0.0)
        {
            for (auto* d : domains)
            {
                field2&      u  = *u_fields[d];
                field2&      v  = *v_fields[d];
                const int    nx = d->get_nx();
                const int    ny = d->get_ny();
                const double hx = d->get_hx();
                const double hy = d->get_hy();
                const double ox = d->get_offset_x() + x_shift;
                const double oy = d->get_offset_y() + y_shift;

                for (int i = 0; i < nx; ++i)
                {
                    for (int j = 0; j < ny; ++j)
                    {
                        u(i, j) = uf(ox + i * hx, oy + (j + 0.5) * hy);
                        v(i, j) = vf(ox + (i + 0.5) * hx, oy + j * hy);
                    }
                }
            }
        }

        void run_nonnewton_operator_pass()
        {
            ns_solver->phys_boundary_update();
            ns_solver->nondiag_shared_boundary_update();
            ns_solver->diag_shared_boundary_update();
            ns_solver->viscosity_update();
            ns_solver->mu_shared_boundary_field_update();
            ns_solver->stress_update();
            ns_solver->tau_xy_shared_boundary_field_update();
            ns_solver->stress_buffer_update();
        }
    };

    void set_dirichlet(Variable2D& var, Domain2DUniform* d, LocationType loc, double val)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
        auto& dom_map = var.boundary_value_map[d];
        auto  it      = dom_map.find(loc);
        if (it != dom_map.end() && it->second != nullptr)
        {
            delete[] it->second;
            it->second = nullptr;
        }
        var.set_boundary_value(d, loc, val);
    }

    void set_neumann(Variable2D& var, Domain2DUniform* d, LocationType loc, double val = 0.0)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
        auto& dom_map = var.boundary_value_map[d];
        auto  it      = dom_map.find(loc);
        if (it != dom_map.end() && it->second != nullptr)
        {
            delete[] it->second;
            it->second = nullptr;
        }
        var.set_boundary_value(d, loc, val);
    }

    struct CheckTracker
    {
        int total  = 0;
        int failed = 0;

        void record(const std::string& name, bool pass, double value, double limit, const std::string& note = "")
        {
            ++total;
            if (!pass)
                ++failed;
            std::cout << (pass ? "  [PASS] " : "  [FAIL] ") << std::left << std::setw(54) << name << " val="
                      << std::scientific << std::setprecision(4) << value << "  tol=" << limit;
            if (!note.empty())
                std::cout << "  (" << note << ")";
            std::cout << "\n";
        }
    };

    // Build 1-domain unit square [0, 1]^2 with exact Dirichlet velocity BCs from SquareField.
    std::unique_ptr<MultiDomainHarness> build_square_1domain(int N, bool enable_mhd)
    {
        auto  h = std::make_unique<MultiDomainHarness>();
        auto* S = h->add_domain(N, N, 1.0, 1.0, "S");
        h->geometry.add_domain(S);
        h->geometry.axis(S, LocationType::XNegative);
        h->geometry.axis(S, LocationType::YNegative);
        h->finalize_geometry_and_fields();

        const std::array<LocationType, 4> locs = {
            LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
        for (LocationType loc : locs)
        {
            h->u_var.set_boundary_type(S, loc, PDEBoundaryType::Dirichlet);
            h->u_var.set_boundary_value(S, loc, SquareField::u);
            h->v_var.set_boundary_type(S, loc, PDEBoundaryType::Dirichlet);
            h->v_var.set_boundary_value(S, loc, SquareField::v);
            set_neumann(h->p_var, S, loc, 0.0);
            set_neumann(h->phi_var, S, loc, 0.0);
        }

        h->init_solvers(enable_mhd);
        return h;
    }

    // Build 1x2 (left|right) split of unit square [0, 1]^2.
    std::unique_ptr<MultiDomainHarness> build_square_1x2(int N, bool enable_mhd)
    {
        const int nx_l = N / 2;
        const int nx_r = N - nx_l;
        auto      h    = std::make_unique<MultiDomainHarness>();
        auto*     L    = h->add_domain(nx_l, N, static_cast<double>(nx_l) / N, 1.0, "L");
        auto*     R    = h->add_domain(nx_r, N, static_cast<double>(nx_r) / N, 1.0, "R");
        h->geometry.connect(L, LocationType::XPositive, R);
        h->geometry.axis(L, LocationType::XNegative);
        h->geometry.axis(L, LocationType::YNegative);
        h->finalize_geometry_and_fields();

        const std::array<LocationType, 4> locs = {
            LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
        for (auto* d : h->domains)
        {
            for (LocationType loc : locs)
            {
                if (h->is_adjacent(d, loc))
                    continue;
                h->u_var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
                h->u_var.set_boundary_value(d, loc, SquareField::u);
                h->v_var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
                h->v_var.set_boundary_value(d, loc, SquareField::v);
                set_neumann(h->p_var, d, loc, 0.0);
                set_neumann(h->phi_var, d, loc, 0.0);
            }
        }

        h->init_solvers(enable_mhd);
        return h;
    }

    // Build 2x1 (bottom/top) split of unit square [0, 1]^2.
    std::unique_ptr<MultiDomainHarness> build_square_2x1(int N, bool enable_mhd)
    {
        const int ny_b = N / 2;
        const int ny_t = N - ny_b;
        auto      h    = std::make_unique<MultiDomainHarness>();
        auto*     B    = h->add_domain(N, ny_b, 1.0, static_cast<double>(ny_b) / N, "B");
        auto*     T    = h->add_domain(N, ny_t, 1.0, static_cast<double>(ny_t) / N, "T");
        h->geometry.connect(B, LocationType::YPositive, T);
        h->geometry.axis(B, LocationType::XNegative);
        h->geometry.axis(B, LocationType::YNegative);
        h->finalize_geometry_and_fields();

        const std::array<LocationType, 4> locs = {
            LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
        for (auto* d : h->domains)
        {
            for (LocationType loc : locs)
            {
                if (h->is_adjacent(d, loc))
                    continue;
                h->u_var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
                h->u_var.set_boundary_value(d, loc, SquareField::u);
                h->v_var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
                h->v_var.set_boundary_value(d, loc, SquareField::v);
                set_neumann(h->p_var, d, loc, 0.0);
                set_neumann(h->phi_var, d, loc, 0.0);
            }
        }

        h->init_solvers(enable_mhd);
        return h;
    }

    // =========================================================================
    // Suite 1: 1-domain vs 1x2 vertical seam equivalence + 3-grid convergence
    //          + 10-step solve_nonnewton()
    // =========================================================================
    void run_suite_1_vertical_seam(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 1: 1-domain vs 1x2 Vertical Seam (du/dx + top seam corner) ===\n";

        // 1a. Single-step operator equivalence at N=32 (mu initialized to 0.0 -> exposes (nx,ny)=0 drop!)
        configure_physics(cp, false, 0.0, 0.0, 0.0, 0.0);
        {
            const int N     = 32;
            const int nx_l  = N / 2;
            auto      h1    = build_square_1domain(N, false);
            auto      h2    = build_square_1x2(N, false);
            auto*     S     = h1->domains[0];
            auto*     L     = h2->domains[0];
            auto*     R     = h2->domains[1];

            h1->clear_all(0.0);
            h2->clear_all(0.0);
            h1->populate_velocity(SquareField::u, SquareField::v);
            h2->populate_velocity(SquareField::u, SquareField::v);
            h1->run_nonnewton_operator_pass();
            h2->run_nonnewton_operator_pass();

            const field2& mu_S  = *h1->mu_fields[S];
            const field2& mu_L  = *h2->mu_fields[L];
            const field2& mu_R  = *h2->mu_fields[R];
            const field2& txy_S = *h1->tau_xy_fields[S];
            const field2& txy_L = *h2->tau_xy_fields[L];
            const field2& txy_R = *h2->tau_xy_fields[R];
            const field2& txx_S = *h1->tau_xx_fields[S];
            const field2& txx_L = *h2->tau_xx_fields[L];
            const field2& txx_R = *h2->tau_xx_fields[R];
            const field2& tyy_S = *h1->tau_yy_fields[S];
            const field2& tyy_L = *h2->tau_yy_fields[L];
            const field2& tyy_R = *h2->tau_yy_fields[R];

            double max_mu_seam_interior = 0.0;
            for (int j = 1; j < N; ++j)
            {
                max_mu_seam_interior = std::max(max_mu_seam_interior, std::abs(mu_L(nx_l, j) - mu_S(nx_l, j)));
                max_mu_seam_interior = std::max(max_mu_seam_interior, std::abs(mu_R(0, j) - mu_S(nx_l, j)));
            }

            const double mu_top_corner_diff =
                std::max(std::abs(mu_L(nx_l, N) - mu_S(nx_l, N)), std::abs(mu_R(0, N) - mu_S(nx_l, N)));
            const double mu_bot_corner_diff =
                std::max(std::abs(mu_L(nx_l, 0) - mu_S(nx_l, 0)), std::abs(mu_R(0, 0) - mu_S(nx_l, 0)));
            const double mu_shared_dup_diff = std::abs(mu_L(nx_l, N) - mu_R(0, N));

            double max_mu_all  = 0.0;
            double max_txy_all = 0.0;
            for (int i = 0; i <= N; ++i)
            {
                for (int j = 0; j <= N; ++j)
                {
                    if (i == N && j == N)
                        continue; // outer unshared top-right corner
                    const double mu_2  = (i < nx_l) ? mu_L(i, j) : mu_R(i - nx_l, j);
                    const double txy_2 = (i < nx_l) ? txy_L(i, j) : txy_R(i - nx_l, j);
                    max_mu_all         = std::max(max_mu_all, std::abs(mu_2 - mu_S(i, j)));
                    max_txy_all        = std::max(max_txy_all, std::abs(txy_2 - txy_S(i, j)));
                    if (i == nx_l)
                    {
                        max_mu_all  = std::max(max_mu_all, std::abs(mu_L(nx_l, j) - mu_S(i, j)));
                        max_txy_all = std::max(max_txy_all, std::abs(txy_L(nx_l, j) - txy_S(i, j)));
                    }
                }
            }

            double max_txx_all = 0.0;
            double max_tyy_all = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    const double txx_2 = (i < nx_l) ? txx_L(i, j) : txx_R(i - nx_l, j);
                    const double tyy_2 = (i < nx_l) ? tyy_L(i, j) : tyy_R(i - nx_l, j);
                    max_txx_all        = std::max(max_txx_all, std::abs(txx_2 - txx_S(i, j)));
                    max_tyy_all        = std::max(max_tyy_all, std::abs(tyy_2 - tyy_S(i, j)));
                }
            }

            tracker.record("S1a: 1x2 seam interior mu vs 1-domain", max_mu_seam_interior <= 1.0e-14, max_mu_seam_interior, 1.0e-14);
            tracker.record("S1a: 1x2 top seam corner (nx,ny) mu vs 1-domain", mu_top_corner_diff <= 1.0e-14, mu_top_corner_diff, 1.0e-14);
            tracker.record("S1a: 1x2 bottom seam corner mu vs 1-domain", mu_bot_corner_diff <= 1.0e-14, mu_bot_corner_diff, 1.0e-14);
            tracker.record("S1a: 1x2 top seam corner L(nx,ny)==R(0,ny)", mu_shared_dup_diff <= 1.0e-15, mu_shared_dup_diff, 1.0e-15);
            tracker.record("S1a: 1x2 full-field mu vs 1-domain", max_mu_all <= 1.0e-14, max_mu_all, 1.0e-14);
            tracker.record("S1a: 1x2 full-field tau_xy vs 1-domain", max_txy_all <= 1.0e-14, max_txy_all, 1.0e-14);
            tracker.record("S1a: 1x2 full-field tau_xx vs 1-domain", max_txx_all <= 1.0e-14, max_txx_all, 1.0e-14);
            tracker.record("S1a: 1x2 full-field tau_yy vs 1-domain", max_tyy_all <= 1.0e-14, max_tyy_all, 1.0e-14);
        }

        // 1b. 3-grid convergence along vertical seam interior vs continuous exact Carreau mu
        {
            const std::array<int, 3> Ns = {32, 64, 128};
            std::array<double, 3>    err_2d {};
            std::array<double, 3>    err_1d {};
            for (std::size_t k = 0; k < Ns.size(); ++k)
            {
                const int    N    = Ns[k];
                const int    nx_l = N / 2;
                const double h    = 1.0 / N;
                auto         h1   = build_square_1domain(N, false);
                auto         h2   = build_square_1x2(N, false);
                h1->clear_all(0.0);
                h2->clear_all(0.0);
                h1->populate_velocity(SquareField::u, SquareField::v);
                h2->populate_velocity(SquareField::u, SquareField::v);
                h1->run_nonnewton_operator_pass();
                h2->run_nonnewton_operator_pass();

                const field2& mu_S = *h1->mu_fields[h1->domains[0]];
                const field2& mu_R = *h2->mu_fields[h2->domains[1]];

                double e1 = 0.0, e2 = 0.0;
                for (int j = 1; j < N; ++j)
                {
                    const double mu_ex = exact_carreau_mu(SquareField::gamma_dot(0.5, j * h), cp);
                    e1                 = std::max(e1, std::abs(mu_S(nx_l, j) - mu_ex));
                    e2                 = std::max(e2, std::abs(mu_R(0, j) - mu_ex));
                }
                err_1d[k] = e1;
                err_2d[k] = e2;
            }
            const double p12 = std::log2(err_2d[0] / err_2d[1]);
            const double p23 = std::log2(err_2d[1] / err_2d[2]);
            std::cout << "  [INFO] S1b 1x2 seam L_inf vs exact: h=1/32:" << err_2d[0] << " (1d:" << err_1d[0]
                      << ")  h=1/64:" << err_2d[1] << " (1d:" << err_1d[1] << ")  h=1/128:" << err_2d[2]
                      << " (1d:" << err_1d[2] << ")  p12=" << std::fixed << std::setprecision(3) << p12
                      << " p23=" << p23 << "\n";
            tracker.record("S1b: 1x2 seam analytical order p23 in [1.9,2.15]", p23 >= 1.90 && p23 <= 2.15, p23, 2.0);
            const double err_ratio = err_2d[2] / err_1d[2];
            tracker.record("S1b: 1x2 seam error == 1-domain error (ratio=1)", std::abs(err_ratio - 1.0) <= 1.0e-12, err_ratio, 1.0);
        }

        // 1c. 10-step full solve_nonnewton() with Carreau (+ MHD when enabled)
        configure_physics(cp, enable_mhd, enable_mhd ? 10.0 : 0.0, 0.0, enable_mhd ? 1.0 : 0.0, 0.0);
        {
            const int N    = 16;
            const int nx_l = N / 2;
            TimeAdvancingConfig::Get().set_dt(1.0e-4);
            TimeAdvancingConfig::Get().set_corr_iter(1);

            auto h1 = build_square_1domain(N, enable_mhd);
            auto h2 = build_square_1x2(N, enable_mhd);
            h1->clear_all(0.0);
            h2->clear_all(0.0);
            h1->populate_velocity(SquareField::u, SquareField::v);
            h2->populate_velocity(SquareField::u, SquareField::v);
            h1->ns_solver->phys_boundary_update();
            h1->ns_solver->nondiag_shared_boundary_update();
            h1->ns_solver->diag_shared_boundary_update();
            h2->ns_solver->phys_boundary_update();
            h2->ns_solver->nondiag_shared_boundary_update();
            h2->ns_solver->diag_shared_boundary_update();

            for (int step = 0; step < 10; ++step)
            {
                h1->ns_solver->solve_nonnewton();
                h2->ns_solver->solve_nonnewton();
            }

            const field2& u_S  = *h1->u_fields[h1->domains[0]];
            const field2& v_S  = *h1->v_fields[h1->domains[0]];
            const field2& mu_S = *h1->mu_fields[h1->domains[0]];
            const field2& u_L  = *h2->u_fields[h2->domains[0]];
            const field2& u_R  = *h2->u_fields[h2->domains[1]];
            const field2& v_L  = *h2->v_fields[h2->domains[0]];
            const field2& v_R  = *h2->v_fields[h2->domains[1]];
            const field2& mu_L = *h2->mu_fields[h2->domains[0]];
            const field2& mu_R = *h2->mu_fields[h2->domains[1]];

            double max_du = 0.0, max_dv = 0.0, max_dmu = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    max_du = std::max(max_du, std::abs(((i < nx_l) ? u_L(i, j) : u_R(i - nx_l, j)) - u_S(i, j)));
                    max_dv = std::max(max_dv, std::abs(((i < nx_l) ? v_L(i, j) : v_R(i - nx_l, j)) - v_S(i, j)));
                }
            }
            for (int i = 0; i <= N; ++i)
            {
                for (int j = 0; j <= N; ++j)
                {
                    if (i == N && j == N)
                        continue;
                    max_dmu = std::max(max_dmu, std::abs(((i < nx_l) ? mu_L(i, j) : mu_R(i - nx_l, j)) - mu_S(i, j)));
                }
            }
            tracker.record("S1c: 10-step 1x2 Carreau+MHD max|du| vs 1-domain", max_du <= 1.0e-9, max_du, 1.0e-9);
            tracker.record("S1c: 10-step 1x2 Carreau+MHD max|dv| vs 1-domain", max_dv <= 1.0e-9, max_dv, 1.0e-9);
            tracker.record("S1c: 10-step 1x2 Carreau+MHD max|dmu| vs 1-domain", max_dmu <= 1.0e-9, max_dmu, 1.0e-9);
        }
    }

    // =========================================================================
    // Suite 2: 1-domain vs 2x1 horizontal seam equivalence + 3-grid convergence
    //          + 10-step solve_nonnewton()
    // =========================================================================
    void run_suite_2_horizontal_seam(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 2: 1-domain vs 2x1 Horizontal Seam (dv/dy + right seam corner) ===\n";

        configure_physics(cp, false, 0.0, 0.0, 0.0, 0.0);
        {
            const int N    = 32;
            const int ny_b = N / 2;
            auto      h1   = build_square_1domain(N, false);
            auto      h2   = build_square_2x1(N, false);
            auto*     S    = h1->domains[0];
            auto*     B    = h2->domains[0];
            auto*     T    = h2->domains[1];

            h1->clear_all(0.0);
            h2->clear_all(0.0);
            h1->populate_velocity(SquareField::u, SquareField::v);
            h2->populate_velocity(SquareField::u, SquareField::v);
            h1->run_nonnewton_operator_pass();
            h2->run_nonnewton_operator_pass();

            const field2& mu_S  = *h1->mu_fields[S];
            const field2& mu_B  = *h2->mu_fields[B];
            const field2& mu_T  = *h2->mu_fields[T];
            const field2& txy_S = *h1->tau_xy_fields[S];
            const field2& txy_B = *h2->tau_xy_fields[B];
            const field2& txy_T = *h2->tau_xy_fields[T];
            const field2& txx_S = *h1->tau_xx_fields[S];
            const field2& txx_B = *h2->tau_xx_fields[B];
            const field2& txx_T = *h2->tau_xx_fields[T];
            const field2& tyy_S = *h1->tau_yy_fields[S];
            const field2& tyy_B = *h2->tau_yy_fields[B];
            const field2& tyy_T = *h2->tau_yy_fields[T];

            double max_mu_seam_interior = 0.0;
            for (int i = 1; i < N; ++i)
            {
                max_mu_seam_interior = std::max(max_mu_seam_interior, std::abs(mu_B(i, ny_b) - mu_S(i, ny_b)));
                max_mu_seam_interior = std::max(max_mu_seam_interior, std::abs(mu_T(i, 0) - mu_S(i, ny_b)));
            }

            const double mu_right_corner_diff =
                std::max(std::abs(mu_B(N, ny_b) - mu_S(N, ny_b)), std::abs(mu_T(N, 0) - mu_S(N, ny_b)));
            const double mu_left_corner_diff =
                std::max(std::abs(mu_B(0, ny_b) - mu_S(0, ny_b)), std::abs(mu_T(0, 0) - mu_S(0, ny_b)));
            const double mu_shared_dup_diff = std::abs(mu_B(N, ny_b) - mu_T(N, 0));

            double max_mu_all  = 0.0;
            double max_txy_all = 0.0;
            for (int i = 0; i <= N; ++i)
            {
                for (int j = 0; j <= N; ++j)
                {
                    if (i == N && j == N)
                        continue;
                    const double mu_2  = (j < ny_b) ? mu_B(i, j) : mu_T(i, j - ny_b);
                    const double txy_2 = (j < ny_b) ? txy_B(i, j) : txy_T(i, j - ny_b);
                    max_mu_all         = std::max(max_mu_all, std::abs(mu_2 - mu_S(i, j)));
                    max_txy_all        = std::max(max_txy_all, std::abs(txy_2 - txy_S(i, j)));
                    if (j == ny_b)
                    {
                        max_mu_all  = std::max(max_mu_all, std::abs(mu_B(i, ny_b) - mu_S(i, j)));
                        max_txy_all = std::max(max_txy_all, std::abs(txy_B(i, ny_b) - txy_S(i, j)));
                    }
                }
            }

            double max_txx_all = 0.0;
            double max_tyy_all = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    const double txx_2 = (j < ny_b) ? txx_B(i, j) : txx_T(i, j - ny_b);
                    const double tyy_2 = (j < ny_b) ? tyy_B(i, j) : tyy_T(i, j - ny_b);
                    max_txx_all        = std::max(max_txx_all, std::abs(txx_2 - txx_S(i, j)));
                    max_tyy_all        = std::max(max_tyy_all, std::abs(tyy_2 - tyy_S(i, j)));
                }
            }

            tracker.record("S2a: 2x1 seam interior mu vs 1-domain", max_mu_seam_interior <= 1.0e-14, max_mu_seam_interior, 1.0e-14);
            tracker.record("S2a: 2x1 right seam corner (nx,ny) mu vs 1-domain", mu_right_corner_diff <= 1.0e-14, mu_right_corner_diff, 1.0e-14);
            tracker.record("S2a: 2x1 left seam corner mu vs 1-domain", mu_left_corner_diff <= 1.0e-14, mu_left_corner_diff, 1.0e-14);
            tracker.record("S2a: 2x1 right seam corner B(nx,ny)==T(nx,0)", mu_shared_dup_diff <= 1.0e-15, mu_shared_dup_diff, 1.0e-15);
            tracker.record("S2a: 2x1 full-field mu vs 1-domain", max_mu_all <= 1.0e-14, max_mu_all, 1.0e-14);
            tracker.record("S2a: 2x1 full-field tau_xy vs 1-domain", max_txy_all <= 1.0e-14, max_txy_all, 1.0e-14);
            tracker.record("S2a: 2x1 full-field tau_xx vs 1-domain", max_txx_all <= 1.0e-14, max_txx_all, 1.0e-14);
            tracker.record("S2a: 2x1 full-field tau_yy vs 1-domain", max_tyy_all <= 1.0e-14, max_tyy_all, 1.0e-14);
        }

        // 2b. 3-grid convergence along horizontal seam interior vs continuous exact Carreau mu
        {
            const std::array<int, 3> Ns = {32, 64, 128};
            std::array<double, 3>    err_2d {};
            std::array<double, 3>    err_1d {};
            for (std::size_t k = 0; k < Ns.size(); ++k)
            {
                const int    N    = Ns[k];
                const int    ny_b = N / 2;
                const double h    = 1.0 / N;
                auto         h1   = build_square_1domain(N, false);
                auto         h2   = build_square_2x1(N, false);
                h1->clear_all(0.0);
                h2->clear_all(0.0);
                h1->populate_velocity(SquareField::u, SquareField::v);
                h2->populate_velocity(SquareField::u, SquareField::v);
                h1->run_nonnewton_operator_pass();
                h2->run_nonnewton_operator_pass();

                const field2& mu_S = *h1->mu_fields[h1->domains[0]];
                const field2& mu_T = *h2->mu_fields[h2->domains[1]];

                double e1 = 0.0, e2 = 0.0;
                for (int i = 1; i < N; ++i)
                {
                    const double mu_ex = exact_carreau_mu(SquareField::gamma_dot(i * h, 0.5), cp);
                    e1                 = std::max(e1, std::abs(mu_S(i, ny_b) - mu_ex));
                    e2                 = std::max(e2, std::abs(mu_T(i, 0) - mu_ex));
                }
                err_1d[k] = e1;
                err_2d[k] = e2;
            }
            const double p12 = std::log2(err_2d[0] / err_2d[1]);
            const double p23 = std::log2(err_2d[1] / err_2d[2]);
            std::cout << "  [INFO] S2b 2x1 seam L_inf vs exact: h=1/32:" << err_2d[0] << " (1d:" << err_1d[0]
                      << ")  h=1/64:" << err_2d[1] << " (1d:" << err_1d[1] << ")  h=1/128:" << err_2d[2]
                      << " (1d:" << err_1d[2] << ")  p12=" << std::fixed << std::setprecision(3) << p12
                      << " p23=" << p23 << "\n";
            tracker.record("S2b: 2x1 seam analytical order p23 in [1.9,2.15]", p23 >= 1.90 && p23 <= 2.15, p23, 2.0);
            const double err_ratio = err_2d[2] / err_1d[2];
            tracker.record("S2b: 2x1 seam error == 1-domain error (ratio=1)", std::abs(err_ratio - 1.0) <= 1.0e-12, err_ratio, 1.0);
        }

        // 2c. 10-step full solve_nonnewton() with Carreau (+ MHD when enabled)
        configure_physics(cp, enable_mhd, enable_mhd ? 10.0 : 0.0, 0.0, enable_mhd ? 1.0 : 0.0, 0.0);
        {
            const int N    = 16;
            const int ny_b = N / 2;
            TimeAdvancingConfig::Get().set_dt(1.0e-4);
            TimeAdvancingConfig::Get().set_corr_iter(1);

            auto h1 = build_square_1domain(N, enable_mhd);
            auto h2 = build_square_2x1(N, enable_mhd);
            h1->clear_all(0.0);
            h2->clear_all(0.0);
            h1->populate_velocity(SquareField::u, SquareField::v);
            h2->populate_velocity(SquareField::u, SquareField::v);
            h1->ns_solver->phys_boundary_update();
            h1->ns_solver->nondiag_shared_boundary_update();
            h1->ns_solver->diag_shared_boundary_update();
            h2->ns_solver->phys_boundary_update();
            h2->ns_solver->nondiag_shared_boundary_update();
            h2->ns_solver->diag_shared_boundary_update();

            for (int step = 0; step < 10; ++step)
            {
                h1->ns_solver->solve_nonnewton();
                h2->ns_solver->solve_nonnewton();
            }

            const field2& u_S  = *h1->u_fields[h1->domains[0]];
            const field2& v_S  = *h1->v_fields[h1->domains[0]];
            const field2& mu_S = *h1->mu_fields[h1->domains[0]];
            const field2& u_B  = *h2->u_fields[h2->domains[0]];
            const field2& u_T  = *h2->u_fields[h2->domains[1]];
            const field2& v_B  = *h2->v_fields[h2->domains[0]];
            const field2& v_T  = *h2->v_fields[h2->domains[1]];
            const field2& mu_B = *h2->mu_fields[h2->domains[0]];
            const field2& mu_T = *h2->mu_fields[h2->domains[1]];

            double max_du = 0.0, max_dv = 0.0, max_dmu = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    max_du = std::max(max_du, std::abs(((j < ny_b) ? u_B(i, j) : u_T(i, j - ny_b)) - u_S(i, j)));
                    max_dv = std::max(max_dv, std::abs(((j < ny_b) ? v_B(i, j) : v_T(i, j - ny_b)) - v_S(i, j)));
                }
            }
            for (int i = 0; i <= N; ++i)
            {
                for (int j = 0; j <= N; ++j)
                {
                    if (i == N && j == N)
                        continue;
                    max_dmu = std::max(max_dmu, std::abs(((j < ny_b) ? mu_B(i, j) : mu_T(i, j - ny_b)) - mu_S(i, j)));
                }
            }
            tracker.record("S2c: 10-step 2x1 Carreau+MHD max|du| vs 1-domain", max_du <= 1.0e-9, max_du, 1.0e-9);
            tracker.record("S2c: 10-step 2x1 Carreau+MHD max|dv| vs 1-domain", max_dv <= 1.0e-9, max_dv, 1.0e-9);
            tracker.record("S2c: 10-step 2x1 Carreau+MHD max|dmu| vs 1-domain", max_dmu <= 1.0e-9, max_dmu, 1.0e-9);
        }
    }

    // Build 5-domain cross-slot: A2=[0,1]^2, A1=[-1,0]x[0,1], A3=[1,2]x[0,1], A4=[0,1]x[-1,0], A5=[0,1]x[1,2]
    struct Cross5Bundle
    {
        std::unique_ptr<MultiDomainHarness> h;
        Domain2DUniform*                    A1 = nullptr;
        Domain2DUniform*                    A2 = nullptr;
        Domain2DUniform*                    A3 = nullptr;
        Domain2DUniform*                    A4 = nullptr;
        Domain2DUniform*                    A5 = nullptr;
    };

    Cross5Bundle build_cross5_analytical_bc(int N2, bool enable_mhd)
    {
        Cross5Bundle b;
        b.h  = std::make_unique<MultiDomainHarness>();
        b.A1 = b.h->add_domain(N2, N2, 1.0, 1.0, "A1");
        b.A2 = b.h->add_domain(N2, N2, 1.0, 1.0, "A2");
        b.A3 = b.h->add_domain(N2, N2, 1.0, 1.0, "A3");
        b.A4 = b.h->add_domain(N2, N2, 1.0, 1.0, "A4");
        b.A5 = b.h->add_domain(N2, N2, 1.0, 1.0, "A5");

        b.h->geometry.connect(b.A2, LocationType::XNegative, b.A1);
        b.h->geometry.connect(b.A2, LocationType::XPositive, b.A3);
        b.h->geometry.connect(b.A2, LocationType::YNegative, b.A4);
        b.h->geometry.connect(b.A2, LocationType::YPositive, b.A5);
        b.h->geometry.axis(b.A2, LocationType::XNegative);
        b.h->geometry.axis(b.A2, LocationType::YNegative);
        b.h->finalize_geometry_and_fields();

        const std::array<LocationType, 4> locs = {
            LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
        for (auto* d : b.h->domains)
        {
            for (LocationType loc : locs)
            {
                if (b.h->is_adjacent(d, loc))
                    continue;
                b.h->u_var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
                b.h->u_var.set_boundary_value(d, loc, CrossGeneralField::u);
                b.h->v_var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
                b.h->v_var.set_boundary_value(d, loc, CrossGeneralField::v);
                set_neumann(b.h->p_var, d, loc, 0.0);
                set_neumann(b.h->phi_var, d, loc, 0.0);
            }
        }
        b.h->init_solvers(enable_mhd);
        return b;
    }

    Cross5Bundle build_cross5_physical_bc(int N2, bool enable_mhd, double u_inlet = 1.0, bool phi_all_neumann = false)
    {
        Cross5Bundle b;
        b.h  = std::make_unique<MultiDomainHarness>();
        b.A1 = b.h->add_domain(N2, N2, 1.0, 1.0, "A1");
        b.A2 = b.h->add_domain(N2, N2, 1.0, 1.0, "A2");
        b.A3 = b.h->add_domain(N2, N2, 1.0, 1.0, "A3");
        b.A4 = b.h->add_domain(N2, N2, 1.0, 1.0, "A4");
        b.A5 = b.h->add_domain(N2, N2, 1.0, 1.0, "A5");

        b.h->geometry.connect(b.A2, LocationType::XNegative, b.A1);
        b.h->geometry.connect(b.A2, LocationType::XPositive, b.A3);
        b.h->geometry.connect(b.A2, LocationType::YNegative, b.A4);
        b.h->geometry.connect(b.A2, LocationType::YPositive, b.A5);
        b.h->geometry.axis(b.A2, LocationType::XNegative);
        b.h->geometry.axis(b.A2, LocationType::YNegative);
        b.h->finalize_geometry_and_fields();

        const std::array<LocationType, 4> locs = {
            LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
        for (auto* d : b.h->domains)
        {
            for (LocationType loc : locs)
            {
                if (b.h->is_adjacent(d, loc))
                    continue;
                set_dirichlet(b.h->u_var, d, loc, 0.0);
                set_dirichlet(b.h->v_var, d, loc, 0.0);
                set_neumann(b.h->p_var, d, loc, 0.0);
                set_neumann(b.h->phi_var, d, loc, 0.0);
            }
        }

        // Left & right inlets
        set_dirichlet(b.h->u_var, b.A1, LocationType::XNegative, u_inlet);
        set_dirichlet(b.h->v_var, b.A1, LocationType::XNegative, 0.0);
        set_dirichlet(b.h->u_var, b.A3, LocationType::XPositive, -u_inlet);
        set_dirichlet(b.h->v_var, b.A3, LocationType::XPositive, 0.0);

        // Bottom & top outlets
        set_neumann(b.h->u_var, b.A4, LocationType::YNegative, 0.0);
        set_neumann(b.h->v_var, b.A4, LocationType::YNegative, 0.0);
        set_dirichlet(b.h->p_var, b.A4, LocationType::YNegative, 0.0);
        set_neumann(b.h->u_var, b.A5, LocationType::YPositive, 0.0);
        set_neumann(b.h->v_var, b.A5, LocationType::YPositive, 0.0);
        set_dirichlet(b.h->p_var, b.A5, LocationType::YPositive, 0.0);

        if (!phi_all_neumann)
        {
            set_dirichlet(b.h->phi_var, b.A1, LocationType::XNegative, 0.0);
            set_dirichlet(b.h->phi_var, b.A3, LocationType::XPositive, 0.0);
            set_dirichlet(b.h->phi_var, b.A4, LocationType::YNegative, 0.0);
            set_dirichlet(b.h->phi_var, b.A5, LocationType::YPositive, 0.0);
        }

        b.h->init_solvers(enable_mhd);
        return b;
    }

    // Independent reference evaluation of true 2nd-order central MAC viscosity at an interior node (x, y)
    template <typename Field>
    double independent_centered_mac_mu(double x, double y, double h, const CarreauParams& cp)
    {
        const double du_dy = (Field::u(x, y + 0.5 * h) - Field::u(x, y - 0.5 * h)) / h;
        const double dv_dx = (Field::v(x + 0.5 * h, y) - Field::v(x - 0.5 * h, y)) / h;

        const double du_dx_hi = (Field::u(x + h, y + 0.5 * h) - Field::u(x - h, y + 0.5 * h)) / (2.0 * h);
        const double du_dx_lo = (Field::u(x + h, y - 0.5 * h) - Field::u(x - h, y - 0.5 * h)) / (2.0 * h);
        const double du_dx    = 0.5 * (du_dx_hi + du_dx_lo);

        const double dv_dy_hi = (Field::v(x + 0.5 * h, y + h) - Field::v(x + 0.5 * h, y - h)) / (2.0 * h);
        const double dv_dy_lo = (Field::v(x - 0.5 * h, y + h) - Field::v(x - 0.5 * h, y - h)) / (2.0 * h);
        const double dv_dy    = 0.5 * (dv_dy_hi + dv_dy_lo);

        const double gd = std::sqrt(2.0 * (du_dx * du_dx + dv_dy * dv_dy) + (du_dy + dv_dx) * (du_dy + dv_dx));
        return exact_carreau_mu(gd, cp);
    }

    // Independent reference evaluation of the physical re-entrant corner stencil at (xc, yc) in {(0,0),(0,1),(1,0),(1,1)}.
    // sx = +1 if vertical arm lies to the right (xc=0), -1 if to the left (xc=1).
    // sy = +1 if horizontal arm lies above (yc=0), -1 if below (yc=1).
    // Note: on the fluid-to-fluid row/col across the seam, use true centered difference;
    //       on the wall-bounded row/col inside the vertical/horizontal arm, use 2nd-order one-sided into the fluid arm.
    template <typename Field>
    double independent_reentrant_corner_mu(double xc, double yc, int sx, int sy, double h, const CarreauParams& cp)
    {
        const double du_dy = (Field::u(xc, yc + 0.5 * h) - Field::u(xc, yc - 0.5 * h)) / h;
        const double dv_dx = (Field::v(xc + 0.5 * h, yc) - Field::v(xc - 0.5 * h, yc)) / h;

        // Horizontal seam row: y_fluid = yc + sy * 0.5*h is fluid on BOTH sides of x = xc (centered!).
        // Wall-bounded row:    y_wall  = yc - sy * 0.5*h has fluid ONLY on side xc + sx * {0, h, 2h} (one-sided!).
        const double y_fluid    = yc + sy * 0.5 * h;
        const double y_wall     = yc - sy * 0.5 * h;
        const double du_dx_cent = (Field::u(xc + h, y_fluid) - Field::u(xc - h, y_fluid)) / (2.0 * h);
        const double du_dx_side = sx * (-3.0 * Field::u(xc, y_wall) + 4.0 * Field::u(xc + sx * h, y_wall) -
                                        Field::u(xc + 2.0 * sx * h, y_wall)) /
                                  (2.0 * h);
        const double du_dx = 0.5 * (du_dx_cent + du_dx_side);

        // Vertical seam col: x_fluid = xc + sx * 0.5*h is fluid on BOTH sides of y = yc (centered!).
        // Wall-bounded col:  x_wall  = xc - sx * 0.5*h has fluid ONLY on side yc + sy * {0, h, 2h} (one-sided!).
        const double x_fluid    = xc + sx * 0.5 * h;
        const double x_wall     = xc - sx * 0.5 * h;
        const double dv_dy_cent = (Field::v(x_fluid, yc + h) - Field::v(x_fluid, yc - h)) / (2.0 * h);
        const double dv_dy_side = sy * (-3.0 * Field::v(x_wall, yc) + 4.0 * Field::v(x_wall, yc + sy * h) -
                                        Field::v(x_wall, yc + 2.0 * sy * h)) /
                                  (2.0 * h);
        const double dv_dy = 0.5 * (dv_dy_cent + dv_dy_side);

        const double gd = std::sqrt(2.0 * (du_dx * du_dx + dv_dy * dv_dy) + (du_dy + dv_dx) * (du_dy + dv_dx));
        return exact_carreau_mu(gd, cp);
    }

    // =========================================================================
    // Suite 3: 5-domain Cross-Slot direct analytical verification + 4-corner
    //          symmetry (Step-1 operator AND 10-step solve_nonnewton)
    // =========================================================================
    void run_suite_3_cross5(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 3: 5-domain Cross-Slot (4 seams + 4 re-entrant corners) ===\n";

        // 3a. Direct analytical field on 3 grids h = 0.1, 0.05, 0.025
        configure_physics(cp, false, 0.0, 0.0, 0.0, 0.0);
        {
            const std::array<int, 3> N2s = {10, 20, 40};
            std::array<double, 3>    err_seam_cont {};
            std::array<double, 3>    err_ref_cont {};
            double                   max_seam_vs_cd2     = 0.0;
            double                   max_corner_vs_ref   = 0.0;
            double                   max_corner_dup_mu   = 0.0;
            double                   max_corner_dup_txy  = 0.0;

            for (std::size_t k = 0; k < N2s.size(); ++k)
            {
                const int    N2 = N2s[k];
                const double h  = 1.0 / N2;
                auto         b  = build_cross5_analytical_bc(N2, false);
                b.h->clear_all(0.0); // Step-1 uninitialized corner state!
                b.h->populate_velocity(CrossGeneralField::u, CrossGeneralField::v);
                b.h->run_nonnewton_operator_pass();

                const field2& mu1  = *b.h->mu_fields[b.A1];
                const field2& mu2  = *b.h->mu_fields[b.A2];
                const field2& mu3  = *b.h->mu_fields[b.A3];
                const field2& mu4  = *b.h->mu_fields[b.A4];
                const field2& mu5  = *b.h->mu_fields[b.A5];
                const field2& txy1 = *b.h->tau_xy_fields[b.A1];
                const field2& txy2 = *b.h->tau_xy_fields[b.A2];
                const field2& txy3 = *b.h->tau_xy_fields[b.A3];
                const field2& txy4 = *b.h->tau_xy_fields[b.A4];
                const field2& txy5 = *b.h->tau_xy_fields[b.A5];

                double e_cont = 0.0;
                double e_ref  = 0.0;

                // All 4 seam interiors: j in [1, N2-1] on x=0, x=1; i in [1, N2-1] on y=0, y=1
                for (int idx = 1; idx < N2; ++idx)
                {
                    // Left seam x=0, y=idx*h
                    {
                        const double y      = idx * h;
                        const double mu_ex  = exact_carreau_mu(CrossGeneralField::gamma_dot(0.0, y), cp);
                        const double mu_cd2 = independent_centered_mac_mu<CrossGeneralField>(0.0, y, h, cp);
                        e_cont              = std::max(e_cont, std::abs(mu2(0, idx) - mu_ex));
                        e_ref               = std::max(e_ref, std::abs(mu_cd2 - mu_ex));
                        if (k == 1)
                        {
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu2(0, idx) - mu_cd2));
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu1(N2, idx) - mu_cd2));
                        }
                    }
                    // Right seam x=1, y=idx*h
                    {
                        const double y      = idx * h;
                        const double mu_ex  = exact_carreau_mu(CrossGeneralField::gamma_dot(1.0, y), cp);
                        const double mu_cd2 = independent_centered_mac_mu<CrossGeneralField>(1.0, y, h, cp);
                        e_cont              = std::max(e_cont, std::abs(mu2(N2, idx) - mu_ex));
                        e_ref               = std::max(e_ref, std::abs(mu_cd2 - mu_ex));
                        if (k == 1)
                        {
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu2(N2, idx) - mu_cd2));
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu3(0, idx) - mu_cd2));
                        }
                    }
                    // Bottom seam y=0, x=idx*h
                    {
                        const double x      = idx * h;
                        const double mu_ex  = exact_carreau_mu(CrossGeneralField::gamma_dot(x, 0.0), cp);
                        const double mu_cd2 = independent_centered_mac_mu<CrossGeneralField>(x, 0.0, h, cp);
                        e_cont              = std::max(e_cont, std::abs(mu2(idx, 0) - mu_ex));
                        e_ref               = std::max(e_ref, std::abs(mu_cd2 - mu_ex));
                        if (k == 1)
                        {
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu2(idx, 0) - mu_cd2));
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu4(idx, N2) - mu_cd2));
                        }
                    }
                    // Top seam y=1, x=idx*h
                    {
                        const double x      = idx * h;
                        const double mu_ex  = exact_carreau_mu(CrossGeneralField::gamma_dot(x, 1.0), cp);
                        const double mu_cd2 = independent_centered_mac_mu<CrossGeneralField>(x, 1.0, h, cp);
                        e_cont              = std::max(e_cont, std::abs(mu2(idx, N2) - mu_ex));
                        e_ref               = std::max(e_ref, std::abs(mu_cd2 - mu_ex));
                        if (k == 1)
                        {
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu2(idx, N2) - mu_cd2));
                            max_seam_vs_cd2 = std::max(max_seam_vs_cd2, std::abs(mu5(idx, 0) - mu_cd2));
                        }
                    }
                }
                err_seam_cont[k] = e_cont;
                err_ref_cont[k]  = e_ref;

                // At h = 0.05 (k==1), verify all 4 re-entrant corners against independent exact physical corner stencil
                if (k == 1)
                {
                    const double ref_00 = independent_reentrant_corner_mu<CrossGeneralField>(0.0, 0.0, +1, +1, h, cp);
                    const double ref_01 = independent_reentrant_corner_mu<CrossGeneralField>(0.0, 1.0, +1, -1, h, cp);
                    const double ref_10 = independent_reentrant_corner_mu<CrossGeneralField>(1.0, 0.0, -1, +1, h, cp);
                    const double ref_11 = independent_reentrant_corner_mu<CrossGeneralField>(1.0, 1.0, -1, -1, h, cp);

                    auto check_triple = [&](double a, double bval, double c, double ref) {
                        max_corner_vs_ref = std::max(max_corner_vs_ref, std::abs(a - ref));
                        max_corner_vs_ref = std::max(max_corner_vs_ref, std::abs(bval - ref));
                        max_corner_vs_ref = std::max(max_corner_vs_ref, std::abs(c - ref));
                        max_corner_dup_mu =
                            std::max(max_corner_dup_mu, std::max({std::abs(a - bval), std::abs(a - c), std::abs(bval - c)}));
                    };

                    check_triple(mu1(N2, 0), mu2(0, 0), mu4(0, N2), ref_00);
                    check_triple(mu1(N2, N2), mu2(0, N2), mu5(0, 0), ref_01);
                    check_triple(mu4(N2, N2), mu2(N2, 0), mu3(0, 0), ref_10);
                    check_triple(mu2(N2, N2), mu3(0, N2), mu5(N2, 0), ref_11);

                    auto check_txy_triple = [&](double a, double bval, double c) {
                        max_corner_dup_txy =
                            std::max(max_corner_dup_txy, std::max({std::abs(a - bval), std::abs(a - c), std::abs(bval - c)}));
                    };
                    check_txy_triple(txy1(N2, 0), txy2(0, 0), txy4(0, N2));
                    check_txy_triple(txy1(N2, N2), txy2(0, N2), txy5(0, 0));
                    check_txy_triple(txy4(N2, N2), txy2(N2, 0), txy3(0, 0));
                    check_txy_triple(txy2(N2, N2), txy3(0, N2), txy5(N2, 0));
                }
            }

            const double p12 = std::log2(err_seam_cont[0] / err_seam_cont[1]);
            const double p23 = std::log2(err_seam_cont[1] / err_seam_cont[2]);
            std::cout << "  [INFO] S3a 5-domain 4-seam L_inf vs exact: h=0.1:" << err_seam_cont[0]
                      << " (cd2:" << err_ref_cont[0] << ")  h=0.05:" << err_seam_cont[1]
                      << " (cd2:" << err_ref_cont[1] << ")  h=0.025:" << err_seam_cont[2]
                      << " (cd2:" << err_ref_cont[2] << ")  p12=" << std::fixed << std::setprecision(3) << p12
                      << " p23=" << p23 << "\n";
            tracker.record("S3a: cross5 4-seam mu == exact centered stencil", max_seam_vs_cd2 <= 1.0e-14, max_seam_vs_cd2, 1.0e-14);
            tracker.record("S3a: cross5 4-seam analytical order p23 in [1.9,2.15]", p23 >= 1.90 && p23 <= 2.15, p23, 2.0);
            tracker.record("S3a: cross5 4-seam error == cd2 ref (ratio=1)", std::abs(err_seam_cont[2] / err_ref_cont[2] - 1.0) <= 1.0e-10, err_seam_cont[2] / err_ref_cont[2], 1.0);
            tracker.record("S3a: cross5 4 re-entrant corners == physical ref", max_corner_vs_ref <= 1.0e-14, max_corner_vs_ref, 1.0e-14);
            tracker.record("S3a: cross5 4 re-entrant corners mu sync dup==0", max_corner_dup_mu <= 1.0e-15, max_corner_dup_mu, 1.0e-15);
            tracker.record("S3a: cross5 4 re-entrant corners tau_xy sync dup==0", max_corner_dup_txy <= 1.0e-15, max_corner_dup_txy, 1.0e-15);
        }

        // 3b. Strictly 4-way symmetric flow: Step-1 operator 4-corner symmetry + 10-step solve_nonnewton()
        {
            const int N2 = 10;
            configure_physics(cp, false, 0.0, 0.0, 0.0, 0.0);
            auto b = build_cross5_physical_bc(N2, false, 1.0);
            b.h->clear_all(0.0); // Step-1 mu=0 exposes 33% (nx,ny)=0 dilution AND wall-ghost asymmetry!
            b.h->populate_velocity(CrossSymmetricField::u, CrossSymmetricField::v);
            b.h->run_nonnewton_operator_pass();

            const field2& mu2  = *b.h->mu_fields[b.A2];
            const field2& txy2 = *b.h->tau_xy_fields[b.A2];
            const field2& txx2 = *b.h->tau_xx_fields[b.A2];
            const field2& tyy2 = *b.h->tau_yy_fields[b.A2];

            auto spread4 = [](double a, double bval, double c, double d) {
                return std::max({a, bval, c, d}) - std::min({a, bval, c, d});
            };

            const double step1_mu_asym  = spread4(mu2(0, 0), mu2(0, N2), mu2(N2, 0), mu2(N2, N2));
            const double step1_txy_asym = spread4(std::abs(txy2(0, 0)),
                                                  std::abs(txy2(0, N2)),
                                                  std::abs(txy2(N2, 0)),
                                                  std::abs(txy2(N2, N2)));
            const double step1_txx_asym = spread4(txx2(0, 0), txx2(0, N2 - 1), txx2(N2 - 1, 0), txx2(N2 - 1, N2 - 1));
            const double step1_tyy_asym = spread4(tyy2(0, 0), tyy2(0, N2 - 1), tyy2(N2 - 1, 0), tyy2(N2 - 1, N2 - 1));

            std::cout << "  [INFO] S3b Step-1 4 corners mu: (0,0)=" << std::scientific << std::setprecision(6)
                      << mu2(0, 0) << " (0,1)=" << mu2(0, N2) << " (1,0)=" << mu2(N2, 0) << " (1,1)=" << mu2(N2, N2)
                      << "\n";
            tracker.record("S3b: Step-1 cross5 4-corner mu symmetry", step1_mu_asym <= 1.0e-14, step1_mu_asym, 1.0e-14);
            tracker.record("S3b: Step-1 cross5 4-corner |tau_xy| symmetry", step1_txy_asym <= 1.0e-14, step1_txy_asym, 1.0e-14);
            tracker.record("S3b: Step-1 cross5 4-corner-cell tau_xx symmetry", step1_txx_asym <= 1.0e-14, step1_txx_asym, 1.0e-14);
            tracker.record("S3b: Step-1 cross5 4-corner-cell tau_yy symmetry", step1_tyy_asym <= 1.0e-14, step1_tyy_asym, 1.0e-14);

            // 10-step full solve_nonnewton() with Carreau (+ MHD when enabled)
            configure_physics(cp, enable_mhd, enable_mhd ? 10.0 : 0.0, 0.0, enable_mhd ? 1.0 : 0.0, 0.0);
            TimeAdvancingConfig::Get().set_dt(2.0e-4);
            TimeAdvancingConfig::Get().set_corr_iter(1);
            auto bm = build_cross5_physical_bc(N2, enable_mhd, 1.0);
            bm.h->clear_all(cp.mu_0 / (cp.mu_ref * cp.Re));
            bm.h->ns_solver->phys_boundary_update();
            bm.h->ns_solver->nondiag_shared_boundary_update();
            bm.h->ns_solver->diag_shared_boundary_update();
            for (int step = 0; step < 10; ++step)
                bm.h->ns_solver->solve_nonnewton();

            const field2& mu2m  = *bm.h->mu_fields[bm.A2];
            const field2& txy2m = *bm.h->tau_xy_fields[bm.A2];
            const field2& txx2m = *bm.h->tau_xx_fields[bm.A2];
            const field2& tyy2m = *bm.h->tau_yy_fields[bm.A2];

            const double s10_mu_asym  = spread4(mu2m(0, 0), mu2m(0, N2), mu2m(N2, 0), mu2m(N2, N2));
            const double s10_txy_asym = spread4(std::abs(txy2m(0, 0)),
                                                std::abs(txy2m(0, N2)),
                                                std::abs(txy2m(N2, 0)),
                                                std::abs(txy2m(N2, N2)));
            const double s10_txx_asym =
                spread4(txx2m(0, 0), txx2m(0, N2 - 1), txx2m(N2 - 1, 0), txx2m(N2 - 1, N2 - 1));
            const double s10_tyy_asym =
                spread4(tyy2m(0, 0), tyy2m(0, N2 - 1), tyy2m(N2 - 1, 0), tyy2m(N2 - 1, N2 - 1));

            tracker.record("S3b: 10-step cross5 MHD 4-corner mu symmetry", s10_mu_asym <= 1.0e-10, s10_mu_asym, 1.0e-10);
            tracker.record("S3b: 10-step cross5 MHD 4-corner |tau_xy| symmetry", s10_txy_asym <= 1.0e-10, s10_txy_asym, 1.0e-10);
            tracker.record("S3b: 10-step cross5 MHD 4-corner-cell tau_xx sym", s10_txx_asym <= 1.0e-10, s10_txx_asym, 1.0e-10);
            tracker.record("S3b: 10-step cross5 MHD 4-corner-cell tau_yy sym", s10_tyy_asym <= 1.0e-10, s10_tyy_asym, 1.0e-10);
        }
    }

    // =========================================================================
    // Suite 4: 3-domain Quarter Cross-Slot (A2_q, A3_q, A5_q) symmetry-axis
    //          invariants + exact match vs Full 5-domain upper-right quadrant
    // =========================================================================
    struct Quarter3Bundle
    {
        std::unique_ptr<MultiDomainHarness> h;
        Domain2DUniform*                    A2 = nullptr;
        Domain2DUniform*                    A3 = nullptr;
        Domain2DUniform*                    A5 = nullptr;
    };

    Quarter3Bundle build_quarter3_physical_bc(int M, bool enable_mhd, double u_inlet = 1.0)
    {
        // M = N2/2; A2=[0,0.5]^2 (MxM), A3=[0.5,1.5]x[0,0.5] (2MxM), A5=[0,0.5]x[0.5,1.5] (Mx2M)
        Quarter3Bundle q;
        q.h  = std::make_unique<MultiDomainHarness>();
        q.A2 = q.h->add_domain(M, M, 0.5, 0.5, "A2");
        q.A3 = q.h->add_domain(2 * M, M, 1.0, 0.5, "A3");
        q.A5 = q.h->add_domain(M, 2 * M, 0.5, 1.0, "A5");

        q.h->geometry.connect(q.A2, LocationType::XPositive, q.A3);
        q.h->geometry.connect(q.A2, LocationType::YPositive, q.A5);
        q.h->geometry.axis(q.A2, LocationType::XNegative);
        q.h->geometry.axis(q.A2, LocationType::YNegative);
        q.h->finalize_geometry_and_fields();

        const std::array<LocationType, 4> locs = {
            LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};
        for (auto* d : q.h->domains)
        {
            for (LocationType loc : locs)
            {
                if (q.h->is_adjacent(d, loc))
                    continue;
                set_dirichlet(q.h->u_var, d, loc, 0.0);
                set_dirichlet(q.h->v_var, d, loc, 0.0);
                set_neumann(q.h->p_var, d, loc, 0.0);
                set_neumann(q.h->phi_var, d, loc, 0.0);
            }
        }

        // x=0 symmetry axis: u=0 (Dirichlet), dv/dx=0 (Neumann)
        set_dirichlet(q.h->u_var, q.A2, LocationType::XNegative, 0.0);
        set_neumann(q.h->v_var, q.A2, LocationType::XNegative, 0.0);
        set_dirichlet(q.h->u_var, q.A5, LocationType::XNegative, 0.0);
        set_neumann(q.h->v_var, q.A5, LocationType::XNegative, 0.0);

        // y=0 symmetry axis: du/dy=0 (Neumann), v=0 (Dirichlet)
        set_neumann(q.h->u_var, q.A2, LocationType::YNegative, 0.0);
        set_dirichlet(q.h->v_var, q.A2, LocationType::YNegative, 0.0);
        set_neumann(q.h->u_var, q.A3, LocationType::YNegative, 0.0);
        set_dirichlet(q.h->v_var, q.A3, LocationType::YNegative, 0.0);

        // Right inlet & upper outlet
        set_dirichlet(q.h->u_var, q.A3, LocationType::XPositive, -u_inlet);
        set_dirichlet(q.h->v_var, q.A3, LocationType::XPositive, 0.0);
        set_neumann(q.h->u_var, q.A5, LocationType::YPositive, 0.0);
        set_neumann(q.h->v_var, q.A5, LocationType::YPositive, 0.0);
        set_dirichlet(q.h->p_var, q.A5, LocationType::YPositive, 0.0);

        set_dirichlet(q.h->phi_var, q.A3, LocationType::XPositive, 0.0);
        set_dirichlet(q.h->phi_var, q.A5, LocationType::YPositive, 0.0);

        q.h->init_solvers(enable_mhd);
        return q;
    }

    void run_suite_4_quarter_cross(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 4: 3-domain Quarter Cross-Slot vs Full 5-domain Upper-Right Quadrant ===\n";

        const int M  = 6;
        const int N2 = 2 * M; // 12

        // 4a. Step-1 operator equivalence & symmetry-axis tau_xy==0 (mu initialized to 0.0)
        configure_physics(cp, false, 0.0, 0.0, 0.0, 0.0);
        {
            auto full = build_cross5_physical_bc(N2, false, 1.0);
            auto qtr  = build_quarter3_physical_bc(M, false, 1.0);

            full.h->clear_all(0.0);
            qtr.h->clear_all(0.0);
            full.h->populate_velocity(CrossSymmetricField::u, CrossSymmetricField::v, 0.0, 0.0);
            // Quarter coordinates (0,0) correspond to full coordinates (0.5, 0.5).
            qtr.h->populate_velocity(CrossSymmetricField::u, CrossSymmetricField::v, 0.5, 0.5);

            full.h->run_nonnewton_operator_pass();
            qtr.h->run_nonnewton_operator_pass();

            // Symmetry axis tau_xy == 0 on x=0 and y=0
            double max_txy_sym_axis = 0.0;
            for (int j = 0; j <= M; ++j)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A2])(0, j)));
            for (int j = 0; j <= N2; ++j)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A5])(0, j)));
            for (int i = 0; i <= M; ++i)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A2])(i, 0)));
            for (int i = 0; i <= N2; ++i)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A3])(i, 0)));

            // Re-entrant corner (M, M) storage agreement across A2, A3, A5
            const double q_mu_a2  = (*qtr.h->mu_fields[qtr.A2])(M, M);
            const double q_mu_a3  = (*qtr.h->mu_fields[qtr.A3])(0, M);
            const double q_mu_a5  = (*qtr.h->mu_fields[qtr.A5])(M, 0);
            const double q_dup_mu = std::max({std::abs(q_mu_a2 - q_mu_a3),
                                              std::abs(q_mu_a2 - q_mu_a5),
                                              std::abs(q_mu_a3 - q_mu_a5)});

            // Full upper-right quadrant vs quarter match on A2, A3, A5
            double max_dmu = 0.0, max_dtxy = 0.0, max_dtxx = 0.0, max_dtyy = 0.0;
            auto   cmp_corner = [&](const field2& fq, const field2& ff, int ox, int oy, bool skip_tr) {
                const int nx = fq.get_nx() - 1;
                const int ny = fq.get_ny() - 1;
                for (int i = 0; i <= nx; ++i)
                {
                    for (int j = 0; j <= ny; ++j)
                    {
                        if (skip_tr && i == nx && j == ny)
                            continue;
                        max_dmu = std::max(max_dmu, std::abs(fq(i, j) - ff(i + ox, j + oy)));
                    }
                }
            };
            auto cmp_corner_txy = [&](const field2& fq, const field2& ff, int ox, int oy, bool skip_tr) {
                const int nx = fq.get_nx() - 1;
                const int ny = fq.get_ny() - 1;
                for (int i = 0; i <= nx; ++i)
                {
                    for (int j = 0; j <= ny; ++j)
                    {
                        if (skip_tr && i == nx && j == ny)
                            continue;
                        max_dtxy = std::max(max_dtxy, std::abs(fq(i, j) - ff(i + ox, j + oy)));
                    }
                }
            };
            auto cmp_cell = [&](const field2& fq, const field2& ff, int ox, int oy, double& out) {
                for (int i = 0; i < fq.get_nx(); ++i)
                    for (int j = 0; j < fq.get_ny(); ++j)
                        out = std::max(out, std::abs(fq(i, j) - ff(i + ox, j + oy)));
            };

            // A2_q has valid re-entrant corner at (M, M) -> do NOT skip_tr!
            // A3_q and A5_q have outer unshared top-right corners at (nx, ny) -> skip_tr = true.
            cmp_corner(*qtr.h->mu_fields[qtr.A2], *full.h->mu_fields[full.A2], M, M, false);
            cmp_corner(*qtr.h->mu_fields[qtr.A3], *full.h->mu_fields[full.A3], 0, M, true);
            cmp_corner(*qtr.h->mu_fields[qtr.A5], *full.h->mu_fields[full.A5], M, 0, true);

            cmp_corner_txy(*qtr.h->tau_xy_fields[qtr.A2], *full.h->tau_xy_fields[full.A2], M, M, false);
            cmp_corner_txy(*qtr.h->tau_xy_fields[qtr.A3], *full.h->tau_xy_fields[full.A3], 0, M, true);
            cmp_corner_txy(*qtr.h->tau_xy_fields[qtr.A5], *full.h->tau_xy_fields[full.A5], M, 0, true);

            cmp_cell(*qtr.h->tau_xx_fields[qtr.A2], *full.h->tau_xx_fields[full.A2], M, M, max_dtxx);
            cmp_cell(*qtr.h->tau_xx_fields[qtr.A3], *full.h->tau_xx_fields[full.A3], 0, M, max_dtxx);
            cmp_cell(*qtr.h->tau_xx_fields[qtr.A5], *full.h->tau_xx_fields[full.A5], M, 0, max_dtxx);

            cmp_cell(*qtr.h->tau_yy_fields[qtr.A2], *full.h->tau_yy_fields[full.A2], M, M, max_dtyy);
            cmp_cell(*qtr.h->tau_yy_fields[qtr.A3], *full.h->tau_yy_fields[full.A3], 0, M, max_dtyy);
            cmp_cell(*qtr.h->tau_yy_fields[qtr.A5], *full.h->tau_yy_fields[full.A5], M, 0, max_dtyy);

            // Also verify re-entrant corner mu matches full's clean corner (0,0) (exposes 33% drop when mu=0!)
            const double corner_vs_full00 = std::abs(q_mu_a2 - (*full.h->mu_fields[full.A2])(0, 0));

            tracker.record("S4a: quarter symmetry-axis tau_xy == 0", max_txy_sym_axis <= 1.0e-15, max_txy_sym_axis, 1.0e-15);
            tracker.record("S4a: quarter re-entrant corner A2==A3==A5 mu", q_dup_mu <= 1.0e-15, q_dup_mu, 1.0e-15);
            tracker.record("S4a: quarter re-entrant corner vs full (0,0)", corner_vs_full00 <= 1.0e-14, corner_vs_full00, 1.0e-14);
            tracker.record("S4a: quarter vs full quadrant mu", max_dmu <= 1.0e-14, max_dmu, 1.0e-14);
            tracker.record("S4a: quarter vs full quadrant tau_xy", max_dtxy <= 1.0e-14, max_dtxy, 1.0e-14);
            tracker.record("S4a: quarter vs full quadrant tau_xx", max_dtxx <= 1.0e-14, max_dtxx, 1.0e-14);
            tracker.record("S4a: quarter vs full quadrant tau_yy", max_dtyy <= 1.0e-14, max_dtyy, 1.0e-14);
        }

        // 4b/4c. 10-step full solve_nonnewton() with Carreau (+ MHD when enabled): Full vs Quarter
        // Covers both default FE + non-incremental (S4b) and production AB3_AB2 + incremental pressure (S4c).
        configure_physics(cp, enable_mhd, enable_mhd ? 10.0 : 0.0, 0.0, enable_mhd ? 1.0 : 0.0, 0.0);
        TimeAdvancingConfig::Get().set_dt(2.0e-4);
        TimeAdvancingConfig::Get().set_corr_iter(1);
        struct QuarterSchemeCase
        {
            TimeScheme2D scheme;
            bool         incremental;
            const char*  prefix;
        };
        for (const QuarterSchemeCase& sc :
             {QuarterSchemeCase {TimeScheme2D::FE, false, "S4b"},
              QuarterSchemeCase {TimeScheme2D::AB3_AB2, true, "S4c (AB3_AB2+inc)"}})
        {
            auto full = build_cross5_physical_bc(N2, enable_mhd, 1.0);
            auto qtr  = build_quarter3_physical_bc(M, enable_mhd, 1.0);

            const double mu_init = cp.mu_0 / (cp.mu_ref * cp.Re);
            full.h->clear_all(mu_init);
            qtr.h->clear_all(mu_init);
            for (auto* h : {full.h.get(), qtr.h.get()})
            {
                h->ns_solver->set_time_scheme(sc.scheme);
                h->ns_solver->set_incremental_pressure(sc.incremental);
                h->ns_solver->setTimeStep(2.0e-4);
                h->ns_solver->phys_boundary_update();
                h->ns_solver->nondiag_shared_boundary_update();
                h->ns_solver->diag_shared_boundary_update();
            }

            for (int step = 0; step < 10; ++step)
            {
                full.h->ns_solver->solve_nonnewton();
                qtr.h->ns_solver->solve_nonnewton();
            }

            double max_txy_sym_axis = 0.0;
            for (int j = 0; j <= M; ++j)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A2])(0, j)));
            for (int j = 0; j <= N2; ++j)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A5])(0, j)));
            for (int i = 0; i <= M; ++i)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A2])(i, 0)));
            for (int i = 0; i <= N2; ++i)
                max_txy_sym_axis = std::max(max_txy_sym_axis, std::abs((*qtr.h->tau_xy_fields[qtr.A3])(i, 0)));

            double      max_du = 0.0, max_dv = 0.0, max_dp = 0.0, max_dmu = 0.0;
            std::string max_du_loc;
            auto        cmp_field = [&](const field2& fq, const field2& ff, int ox, int oy, double& out, const char* tag) {
                for (int i = 0; i < fq.get_nx(); ++i)
                    for (int j = 0; j < fq.get_ny(); ++j)
                    {
                        const double d = std::abs(fq(i, j) - ff(i + ox, j + oy));
                        if (d > out)
                        {
                            out = d;
                            if (tag != nullptr)
                                max_du_loc = std::string(tag) + "(" + std::to_string(i) + "," + std::to_string(j) +
                                             ") q=" + std::to_string(fq(i, j)) + " f=" + std::to_string(ff(i + ox, j + oy));
                        }
                    }
            };
            cmp_field(*qtr.h->u_fields[qtr.A2], *full.h->u_fields[full.A2], M, M, max_du, "A2");
            cmp_field(*qtr.h->u_fields[qtr.A3], *full.h->u_fields[full.A3], 0, M, max_du, "A3");
            cmp_field(*qtr.h->u_fields[qtr.A5], *full.h->u_fields[full.A5], M, 0, max_du, "A5");
            std::cout << "  [INFO] " << sc.prefix << " max|du| at " << max_du_loc << "\n";

            cmp_field(*qtr.h->v_fields[qtr.A2], *full.h->v_fields[full.A2], M, M, max_dv, nullptr);
            cmp_field(*qtr.h->v_fields[qtr.A3], *full.h->v_fields[full.A3], 0, M, max_dv, nullptr);
            cmp_field(*qtr.h->v_fields[qtr.A5], *full.h->v_fields[full.A5], M, 0, max_dv, nullptr);

            cmp_field(*qtr.h->p_fields[qtr.A2], *full.h->p_fields[full.A2], M, M, max_dp, nullptr);
            cmp_field(*qtr.h->p_fields[qtr.A3], *full.h->p_fields[full.A3], 0, M, max_dp, nullptr);
            cmp_field(*qtr.h->p_fields[qtr.A5], *full.h->p_fields[full.A5], M, 0, max_dp, nullptr);

            auto cmp_mu = [&](const field2& fq, const field2& ff, int ox, int oy, bool skip_tr) {
                const int nx = fq.get_nx() - 1;
                const int ny = fq.get_ny() - 1;
                for (int i = 0; i <= nx; ++i)
                {
                    for (int j = 0; j <= ny; ++j)
                    {
                        if (skip_tr && i == nx && j == ny)
                            continue;
                        max_dmu = std::max(max_dmu, std::abs(fq(i, j) - ff(i + ox, j + oy)));
                    }
                }
            };
            cmp_mu(*qtr.h->mu_fields[qtr.A2], *full.h->mu_fields[full.A2], M, M, false);
            cmp_mu(*qtr.h->mu_fields[qtr.A3], *full.h->mu_fields[full.A3], 0, M, true);
            cmp_mu(*qtr.h->mu_fields[qtr.A5], *full.h->mu_fields[full.A5], M, 0, true);

            const std::string pfx(sc.prefix);
            tracker.record(pfx + ": 10-step quarter symmetry-axis tau_xy == 0", max_txy_sym_axis <= 1.0e-15, max_txy_sym_axis, 1.0e-15);
            tracker.record(pfx + ": 10-step quarter vs full max|du|", max_du <= 1.0e-9, max_du, 1.0e-9);
            tracker.record(pfx + ": 10-step quarter vs full max|dv|", max_dv <= 1.0e-9, max_dv, 1.0e-9);
            tracker.record(pfx + ": 10-step quarter vs full max|dp|", max_dp <= 1.0e-9, max_dp, 1.0e-9);
            tracker.record(pfx + ": 10-step quarter vs full max|dmu|", max_dmu <= 1.0e-9, max_dmu, 1.0e-9);
        }
    }

    // =========================================================================
    // Suite 5: MHD Bz!=0 corner/OOB safety & corr_iter=2 projection sync
    // =========================================================================
    void run_suite_5_mhd_and_corr_iter(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 5: MHD (Bz!=0) Corner/OOB & corr_iter=2 Projection Sync ===\n";

        // 5a. 1-domain vs 1x2 with corr_iter=2 on Newtonian solve() (exercises ns_solver2d.cpp)
        configure_physics(cp, false, 0.0, 0.0, 0.0, 0.0);
        PhysicsConfig::Get().set_model_type(0);
        PhysicsConfig::Get().set_nu(0.05);
        TimeAdvancingConfig::Get().set_dt(1.0e-4);
        TimeAdvancingConfig::Get().set_corr_iter(2);
        {
            const int N    = 16;
            const int nx_l = N / 2;
            auto      h1   = build_square_1domain(N, false);
            auto      h2   = build_square_1x2(N, false);
            h1->clear_all(0.0);
            h2->clear_all(0.0);
            h1->populate_velocity(SquareField::u, SquareField::v);
            h2->populate_velocity(SquareField::u, SquareField::v);
            h1->ns_solver->phys_boundary_update();
            h1->ns_solver->nondiag_shared_boundary_update();
            h1->ns_solver->diag_shared_boundary_update();
            h2->ns_solver->phys_boundary_update();
            h2->ns_solver->nondiag_shared_boundary_update();
            h2->ns_solver->diag_shared_boundary_update();

            for (int step = 0; step < 5; ++step)
            {
                h1->ns_solver->solve();
                h2->ns_solver->solve();
            }

            const field2& u_S = *h1->u_fields[h1->domains[0]];
            const field2& v_S = *h1->v_fields[h1->domains[0]];
            const field2& u_L = *h2->u_fields[h2->domains[0]];
            const field2& u_R = *h2->u_fields[h2->domains[1]];
            const field2& v_L = *h2->v_fields[h2->domains[0]];
            const field2& v_R = *h2->v_fields[h2->domains[1]];

            double max_du = 0.0, max_dv = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    max_du = std::max(max_du, std::abs(((i < nx_l) ? u_L(i, j) : u_R(i - nx_l, j)) - u_S(i, j)));
                    max_dv = std::max(max_dv, std::abs(((i < nx_l) ? v_L(i, j) : v_R(i - nx_l, j)) - v_S(i, j)));
                }
            }
            tracker.record("S5a: 5-step corr_iter=2 Newtonian 1x2 max|du|", max_du <= 1.0e-9, max_du, 1.0e-9);
            tracker.record("S5a: 5-step corr_iter=2 Newtonian 1x2 max|dv|", max_dv <= 1.0e-9, max_dv, 1.0e-9);
        }

        // 5b. 5-step corr_iter=2 Carreau+MHD Full 5-domain vs Quarter 3-domain
        configure_physics(cp, enable_mhd, enable_mhd ? 10.0 : 0.0, 0.0, enable_mhd ? 1.0 : 0.0, 0.0);
        TimeAdvancingConfig::Get().set_dt(2.0e-4);
        TimeAdvancingConfig::Get().set_corr_iter(2);
        {
            const int    M       = 6;
            const int    N2      = 2 * M;
            const double mu_init = cp.mu_0 / (cp.mu_ref * cp.Re);
            auto         full    = build_cross5_physical_bc(N2, enable_mhd, 1.0);
            auto         qtr     = build_quarter3_physical_bc(M, enable_mhd, 1.0);

            full.h->clear_all(mu_init);
            qtr.h->clear_all(mu_init);
            full.h->ns_solver->phys_boundary_update();
            full.h->ns_solver->nondiag_shared_boundary_update();
            full.h->ns_solver->diag_shared_boundary_update();
            qtr.h->ns_solver->phys_boundary_update();
            qtr.h->ns_solver->nondiag_shared_boundary_update();
            qtr.h->ns_solver->diag_shared_boundary_update();

            for (int step = 0; step < 5; ++step)
            {
                full.h->ns_solver->solve_nonnewton();
                qtr.h->ns_solver->solve_nonnewton();
            }

            double max_du = 0.0, max_dv = 0.0;
            auto   cmp = [](const field2& fq, const field2& ff, int ox, int oy, double& out) {
                for (int i = 0; i < fq.get_nx(); ++i)
                    for (int j = 0; j < fq.get_ny(); ++j)
                        out = std::max(out, std::abs(fq(i, j) - ff(i + ox, j + oy)));
            };
            cmp(*qtr.h->u_fields[qtr.A2], *full.h->u_fields[full.A2], M, M, max_du);
            cmp(*qtr.h->u_fields[qtr.A3], *full.h->u_fields[full.A3], 0, M, max_du);
            cmp(*qtr.h->u_fields[qtr.A5], *full.h->u_fields[full.A5], M, 0, max_du);
            cmp(*qtr.h->v_fields[qtr.A2], *full.h->v_fields[full.A2], M, M, max_dv);
            cmp(*qtr.h->v_fields[qtr.A3], *full.h->v_fields[full.A3], 0, M, max_dv);
            cmp(*qtr.h->v_fields[qtr.A5], *full.h->v_fields[full.A5], M, 0, max_dv);

            tracker.record("S5b: 5-step corr_iter=2 quarter vs full max|du|", max_du <= 1.0e-9, max_du, 1.0e-9);
            tracker.record("S5b: 5-step corr_iter=2 quarter vs full max|dv|", max_dv <= 1.0e-9, max_dv, 1.0e-9);
        }

        // 5c. 5-step Carreau+MHD with Bz=1.0 (exercises solveElectricPotential + phys_boundary_update_phi OOB & corners)
        if (enable_mhd)
        {
            configure_physics(cp, true, 10.0, 0.0, 0.0, 1.0);
            TimeAdvancingConfig::Get().set_dt(1.0e-4);
            TimeAdvancingConfig::Get().set_corr_iter(2);
            const int N    = 16;
            const int nx_l = N / 2;
            auto      h1   = build_square_1domain(N, true);
            auto      h2   = build_square_1x2(N, true);
            h1->clear_all(0.0);
            h2->clear_all(0.0);
            h1->populate_velocity(SquareField::u, SquareField::v);
            h2->populate_velocity(SquareField::u, SquareField::v);
            h1->ns_solver->phys_boundary_update();
            h1->ns_solver->nondiag_shared_boundary_update();
            h1->ns_solver->diag_shared_boundary_update();
            h2->ns_solver->phys_boundary_update();
            h2->ns_solver->nondiag_shared_boundary_update();
            h2->ns_solver->diag_shared_boundary_update();

            for (int step = 0; step < 5; ++step)
            {
                h1->ns_solver->solve_nonnewton();
                h2->ns_solver->solve_nonnewton();
            }

            const field2& u_S = *h1->u_fields[h1->domains[0]];
            const field2& v_S = *h1->v_fields[h1->domains[0]];
            const field2& u_L = *h2->u_fields[h2->domains[0]];
            const field2& u_R = *h2->u_fields[h2->domains[1]];
            const field2& v_L = *h2->v_fields[h2->domains[0]];
            const field2& v_R = *h2->v_fields[h2->domains[1]];

            const field2& phi_S = *h1->phi_fields[h1->domains[0]];
            const field2& phi_L = *h2->phi_fields[h2->domains[0]];
            const field2& phi_R = *h2->phi_fields[h2->domains[1]];

            double sum_phi_1 = 0.0, sum_phi_2 = 0.0;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                {
                    sum_phi_1 += phi_S(i, j);
                    sum_phi_2 += (i < nx_l) ? phi_L(i, j) : phi_R(i - nx_l, j);
                }
            const double mean_shift = (sum_phi_2 - sum_phi_1) / (N * N);

            double max_du = 0.0, max_dv = 0.0, max_dphi = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    max_du   = std::max(max_du, std::abs(((i < nx_l) ? u_L(i, j) : u_R(i - nx_l, j)) - u_S(i, j)));
                    max_dv   = std::max(max_dv, std::abs(((i < nx_l) ? v_L(i, j) : v_R(i - nx_l, j)) - v_S(i, j)));
                    max_dphi = std::max(
                        max_dphi, std::abs((((i < nx_l) ? phi_L(i, j) : phi_R(i - nx_l, j)) - mean_shift) - phi_S(i, j)));
                }
            }
            std::cout << "  [INFO] S5c max|dphi_centered|=" << std::scientific << max_dphi << "\n";
            tracker.record("S5c: 5-step Bz=1 corr_iter=2 1x2 max|du|", max_du <= 1.0e-7, max_du, 1.0e-7);
            tracker.record("S5c: 5-step Bz=1 corr_iter=2 1x2 max|dv|", max_dv <= 1.0e-7, max_dv, 1.0e-7);
        }
    }

    // =========================================================================
    // Suite 6: Tier 3 P0 Time Integration (AB3_AB2 / AB2) & Incremental Pressure
    // =========================================================================
    double compute_harness_max_div(const MultiDomainHarness& h)
    {
        double max_div = 0.0;
        for (auto* d : h.domains)
        {
            const field2& u          = *h.u_fields.at(d);
            const field2& v          = *h.v_fields.at(d);
            const double* u_xpos_buf = h.u_var.buffer_map.at(d).at(LocationType::XPositive);
            const double* v_ypos_buf = h.v_var.buffer_map.at(d).at(LocationType::YPositive);
            const int     nx         = d->get_nx();
            const int     ny         = d->get_ny();
            const double  hx         = d->get_hx();
            const double  hy         = d->get_hy();
            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    const double ur  = (i + 1 < nx) ? u(i + 1, j) : u_xpos_buf[j];
                    const double vt  = (j + 1 < ny) ? v(i, j + 1) : v_ypos_buf[i];
                    const double div = (ur - u(i, j)) / hx + (vt - v(i, j)) / hy;
                    max_div          = std::max(max_div, std::abs(div));
                }
            }
        }
        return max_div;
    }

    struct Snapshot2D
    {
        std::vector<field2> u;
        std::vector<field2> v;
        std::vector<field2> p;
        double              max_div = 0.0;
        double              dt_last = 0.0;
    };

    struct ErrorNorms2D
    {
        double u_l2     = 0.0;
        double u_linf   = 0.0;
        double v_l2     = 0.0;
        double v_linf   = 0.0;
        double p_l2     = 0.0;
        double p_linf   = 0.0;
        double p_int_l2 = 0.0;
    };

    ErrorNorms2D compute_snapshot_diff(const Snapshot2D& a, const Snapshot2D& b, bool remove_p_mean)
    {
        ErrorNorms2D err;
        double       p_diff_sum   = 0.0;
        long long    p_diff_count = 0;
        if (remove_p_mean)
        {
            for (std::size_t d = 0; d < a.p.size(); ++d)
            {
                const int nx = a.p[d].get_nx();
                const int ny = a.p[d].get_ny();
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        p_diff_sum += (a.p[d](i, j) - b.p[d](i, j));
                p_diff_count += static_cast<long long>(nx) * ny;
            }
        }
        const double p_shift = (remove_p_mean && p_diff_count > 0) ? (p_diff_sum / static_cast<double>(p_diff_count)) : 0.0;

        double    u_sq = 0.0, v_sq = 0.0, p_sq = 0.0, p_int_sq = 0.0;
        long long u_cnt = 0, v_cnt = 0, p_cnt = 0, p_int_cnt = 0;

        for (std::size_t d = 0; d < a.u.size(); ++d)
        {
            const int nx = a.u[d].get_nx();
            const int ny = a.u[d].get_ny();
            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    const double du = std::abs(a.u[d](i, j) - b.u[d](i, j));
                    const double dv = std::abs(a.v[d](i, j) - b.v[d](i, j));
                    const double dp = std::abs((a.p[d](i, j) - b.p[d](i, j)) - p_shift);
                    u_sq += du * du;
                    v_sq += dv * dv;
                    p_sq += dp * dp;
                    err.u_linf = std::max(err.u_linf, du);
                    err.v_linf = std::max(err.v_linf, dv);
                    err.p_linf = std::max(err.p_linf, dp);
                    ++u_cnt;
                    ++v_cnt;
                    ++p_cnt;
                    if (j >= 2 && j < ny - 2)
                    {
                        p_int_sq += dp * dp;
                        ++p_int_cnt;
                    }
                }
            }
        }
        err.u_l2     = std::sqrt(u_sq / std::max<long long>(u_cnt, 1));
        err.v_l2     = std::sqrt(v_sq / std::max<long long>(v_cnt, 1));
        err.p_l2     = std::sqrt(p_sq / std::max<long long>(p_cnt, 1));
        err.p_int_l2 = std::sqrt(p_int_sq / std::max<long long>(p_int_cnt, 1));
        return err;
    }

    void run_suite_6_time_integration_and_ipc(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 6: Tier 3 P0 Time Integration (AB3_AB2/AB2) & Incremental Pressure ===\n";

        // -----------------------------------------------------------------
        // S6a: Unsteady Analytical Taylor-Green Vortex on [0, pi] x [0, pi]
        //      3-level dt refinement (dt, dt/2, dt/4) with proportional
        //      truncated dt_last = 0.37 * dt_base, exact BCs on all 4 walls
        // -----------------------------------------------------------------
        {
            const int    N     = 32;
            const double L_box = kPi;
            const double nu_tg = 0.05;
            const double T_end = 0.20;

            auto tg_u = [nu_tg](double x, double y, double t) {
                return std::sin(x) * std::cos(y) * std::exp(-2.0 * nu_tg * t);
            };
            auto tg_v = [nu_tg](double x, double y, double t) {
                return -std::cos(x) * std::sin(y) * std::exp(-2.0 * nu_tg * t);
            };
            auto tg_p = [nu_tg](double x, double y, double t) {
                return 0.25 * (std::cos(2.0 * x) + std::cos(2.0 * y)) * std::exp(-4.0 * nu_tg * t);
            };

            auto run_tg = [&](TimeScheme2D scheme, bool inc_p, int n_base_steps, bool init_exact_p0) -> Snapshot2D {
                EnvironmentConfig& env_cfg     = EnvironmentConfig::Get();
                PhysicsConfig&     physics_cfg = PhysicsConfig::Get();
                env_cfg.showGmresRes           = false;
                env_cfg.showCurrentStep        = false;
                physics_cfg.set_Re(1.0 / nu_tg);
                physics_cfg.set_nu(nu_tg);
                physics_cfg.set_model_type(0);
                physics_cfg.use_dimensionless_viscosity = false;
                physics_cfg.set_enable_mhd(false);
                physics_cfg.set_Ha(0.0);

                MultiDomainHarness h;
                auto*              S = h.add_domain(N, N, L_box, L_box, "S");
                h.geometry.add_domain(S);
                h.geometry.axis(S, LocationType::XNegative);
                h.geometry.axis(S, LocationType::YNegative);
                h.finalize_geometry_and_fields();

                // Free-slip symmetry BCs exact for Taylor-Green on [0, pi]^2
                set_dirichlet(h.u_var, S, LocationType::XNegative, 0.0);
                set_dirichlet(h.u_var, S, LocationType::XPositive, 0.0);
                set_neumann(h.u_var, S, LocationType::YNegative, 0.0);
                set_neumann(h.u_var, S, LocationType::YPositive, 0.0);

                set_neumann(h.v_var, S, LocationType::XNegative, 0.0);
                set_neumann(h.v_var, S, LocationType::XPositive, 0.0);
                set_dirichlet(h.v_var, S, LocationType::YNegative, 0.0);
                set_dirichlet(h.v_var, S, LocationType::YPositive, 0.0);

                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                    set_neumann(h.p_var, S, loc, 0.0);

                const double dt_base = T_end / static_cast<double>(n_base_steps);
                TimeAdvancingConfig::Get().set_dt(dt_base);
                TimeAdvancingConfig::Get().set_corr_iter(1);
                h.clear_all(nu_tg);
                h.init_solvers(false, 1.0e-15);
                h.ns_solver->set_time_scheme(scheme);
                h.ns_solver->set_incremental_pressure(inc_p);

                h.populate_velocity([&](double x, double y) { return tg_u(x, y, 0.0); },
                                    [&](double x, double y) { return tg_v(x, y, 0.0); });
                if (inc_p && init_exact_p0)
                {
                    field2&      pf = *h.p_fields[S];
                    const double hx = S->get_hx();
                    const double hy = S->get_hy();
                    for (int i = 0; i < N; ++i)
                        for (int j = 0; j < N; ++j)
                            pf(i, j) = tg_p((i + 0.5) * hx, (j + 0.5) * hy, 0.0);
                    h.ns_solver->init_physical_pressure_from_p_var(1.0);
                }
                h.ns_solver->phys_boundary_update();
                h.ns_solver->nondiag_shared_boundary_update();
                h.ns_solver->diag_shared_boundary_update();

                // Build schedule with (n_base_steps - 1) full steps + two unequal final steps (0.63*dt, 0.37*dt)
                // summing to exact T_end so every refinement level exercises variable-step weights & truncated dt_last.
                std::vector<double> step_dts;
                step_dts.reserve(static_cast<std::size_t>(n_base_steps + 1));
                for (int s = 0; s < n_base_steps - 1; ++s)
                    step_dts.push_back(dt_base);
                step_dts.push_back(0.63 * dt_base);
                step_dts.push_back(0.37 * dt_base);

                Snapshot2D snap;
                double     dt_last    = dt_base;
                double     max_div_st = 0.0;

                for (double dt_step : step_dts)
                {
                    TimeAdvancingConfig::Get().set_dt(dt_step);
                    h.ns_solver->setTimeStep(dt_step);
                    h.ns_solver->solve_nonnewton();
                    dt_last    = dt_step;
                    max_div_st = std::max(max_div_st, compute_harness_max_div(h));
                }

                snap.max_div = max_div_st;
                snap.dt_last = dt_last;
                snap.u.push_back(*h.u_fields[S]);
                snap.v.push_back(*h.v_fields[S]);
                field2 p_phys = *h.p_fields[S];
                if (!inc_p)
                    p_phys *= (1.0 / dt_last);
                snap.p.push_back(std::move(p_phys));
                return snap;
            };

            const std::array<int, 3> n_steps = {20, 40, 80}; // dt_base = 0.01, 0.005, 0.0025
            const Snapshot2D         ref     = run_tg(TimeScheme2D::AB3_AB2, true, 640, true);

            // Continuous exact snapshot at T_end for direct analytical verification
            Snapshot2D exact_snap;
            {
                const double hx = L_box / N;
                const double hy = L_box / N;
                field2       uf(N, N, "u_ex");
                field2       vf(N, N, "v_ex");
                field2       pf(N, N, "p_ex");
                for (int i = 0; i < N; ++i)
                {
                    for (int j = 0; j < N; ++j)
                    {
                        uf(i, j) = tg_u(i * hx, (j + 0.5) * hy, T_end);
                        vf(i, j) = tg_v((i + 0.5) * hx, j * hy, T_end);
                        pf(i, j) = tg_p((i + 0.5) * hx, (j + 0.5) * hy, T_end);
                    }
                }
                exact_snap.u.push_back(std::move(uf));
                exact_snap.v.push_back(std::move(vf));
                exact_snap.p.push_back(std::move(pf));
            }

            std::array<ErrorNorms2D, 3> err_t3, err_fe;
            double                      max_div_t3 = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                const Snapshot2D s_t3 = run_tg(TimeScheme2D::AB3_AB2, true, n_steps[k], true);
                const Snapshot2D s_fe = run_tg(TimeScheme2D::FE, false, n_steps[k], false);
                err_t3[k]             = compute_snapshot_diff(s_t3, ref, true);
                err_fe[k]             = compute_snapshot_diff(s_fe, ref, true);
                max_div_t3            = std::max(max_div_t3, s_t3.max_div);
            }
            const ErrorNorms2D anal_t3_finest = compute_snapshot_diff(ref, exact_snap, true);

            const double ord_u_t3 = std::log2(err_t3[1].u_l2 / err_t3[2].u_l2);
            const double ord_v_t3 = std::log2(err_t3[1].v_l2 / err_t3[2].v_l2);
            const double ord_p_l2 = std::log2(err_t3[1].p_l2 / err_t3[2].p_l2);
            const double ord_p_li = std::log2(err_t3[1].p_linf / err_t3[2].p_linf);
            const double ord_p_fe = std::log2(err_fe[1].p_l2 / err_fe[2].p_l2);

            std::cout << "  [INFO] S6a TG analytical (truncated dt_last=0.37*dt_base, T=" << T_end << ")\n";
            for (int k = 0; k < 3; ++k)
            {
                const double dt_b = T_end / static_cast<double>(n_steps[k]);
                std::cout << "    dt=" << std::scientific << std::setprecision(4) << dt_b
                          << " | T3(ab3_ab2+inc) u_L2=" << err_t3[k].u_l2 << " v_L2=" << err_t3[k].v_l2
                          << " p_L2=" << err_t3[k].p_l2 << " p_Linf=" << err_t3[k].p_linf
                          << " | FE(fe+noninc) u_L2=" << err_fe[k].u_l2 << " p_L2=" << err_fe[k].p_l2 << "\n";
            }
            std::cout << "    T3 orders (dt/2->dt/4): u=" << std::fixed << std::setprecision(3) << ord_u_t3
                      << " v=" << ord_v_t3 << " p_L2=" << ord_p_l2 << " p_Linf=" << ord_p_li
                      << " | FE p_L2=" << ord_p_fe << "\n";
            std::cout << "    Direct vs continuous exact TG (N=32): u_L2=" << std::scientific << anal_t3_finest.u_l2
                      << " p_L2=" << anal_t3_finest.p_l2 << "\n";

            tracker.record("S6a: TG ab3_ab2+inc u temporal order in [1.9,2.1]",
                           ord_u_t3 >= 1.9 && ord_u_t3 <= 2.1,
                           ord_u_t3,
                           2.0);
            tracker.record("S6a: TG ab3_ab2+inc v temporal order in [1.9,2.1]",
                           ord_v_t3 >= 1.9 && ord_v_t3 <= 2.1,
                           ord_v_t3,
                           2.0);
            tracker.record("S6a: TG ab3_ab2+inc p_L2 temporal order in [1.9,2.1]",
                           ord_p_l2 >= 1.9 && ord_p_l2 <= 2.1,
                           ord_p_l2,
                           2.0);
            tracker.record("S6a: TG ab3_ab2+inc p_Linf temporal order in [1.9,2.1]",
                           ord_p_li >= 1.9 && ord_p_li <= 2.1,
                           ord_p_li,
                           2.0);
            tracker.record("S6a: TG ab3_ab2+inc p order > FE+noninc order",
                           ord_p_l2 > ord_p_fe + 0.5,
                           ord_p_l2 - ord_p_fe,
                           0.5);
            tracker.record("S6a: TG ab3_ab2+inc all-step max|div u| < 1e-12", max_div_t3 < 1.0e-12, max_div_t3, 1.0e-12);
        }

        // -----------------------------------------------------------------
        // S6b: Unsteady Non-Newtonian Carreau + MHD + No-Slip Walls (dp/dn != 0)
        //      + Startup-to-Base dt switch + Proportional Truncated dt_last
        //      on 2-Domain Split [0, 2] x [0, 1]
        // -----------------------------------------------------------------
        {
            const int     nx_l        = 16;
            const int     nx_r        = 16;
            const int     ny          = 16;
            const double  lx_d        = 1.0;
            const double  ly_d        = 1.0;
            const double  T_end       = 0.08;
            CarreauParams cp_unsteady = cp;
            cp_unsteady.Re            = 200.0;

            auto run_carreau_mhd_box = [&](TimeScheme2D scheme, bool inc_p, int n_base_steps) -> Snapshot2D {
                configure_physics(cp_unsteady, enable_mhd, 5.0, 0.0, 1.0, 0.0);

                MultiDomainHarness h;
                auto*              L = h.add_domain(nx_l, ny, lx_d, ly_d, "L");
                auto*              R = h.add_domain(nx_r, ny, lx_d, ly_d, "R");
                h.geometry.connect(L, LocationType::XPositive, R);
                h.geometry.axis(L, LocationType::XNegative);
                h.geometry.axis(L, LocationType::YNegative);
                h.finalize_geometry_and_fields();

                // Homogeneous no-slip walls (u=v=0) on all 4 sides -> smooth compatible IC,
                // strong shear-thinning Carreau viscosity variation, and non-zero dp/dn on walls.
                for (auto* d : h.domains)
                {
                    for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                    {
                        if (h.is_adjacent(d, loc))
                            continue;
                        set_dirichlet(h.u_var, d, loc, 0.0);
                        set_dirichlet(h.v_var, d, loc, 0.0);
                        set_neumann(h.p_var, d, loc, 0.0);
                        set_neumann(h.phi_var, d, loc, 0.0);
                    }
                }

                const double dt_base    = T_end / static_cast<double>(n_base_steps);
                const double dt_startup = 0.5 * dt_base;
                TimeAdvancingConfig::Get().set_dt(dt_startup);
                TimeAdvancingConfig::Get().set_corr_iter(1);
                h.clear_all(0.0);
                h.init_solvers(enable_mhd, 1.0e-15);
                h.ns_solver->set_time_scheme(scheme);
                h.ns_solver->set_incremental_pressure(inc_p);

                // Smooth discretely divergence-free initial condition compatible with u=v=0 walls:
                // exact MAC curl of psi(x,y) = A * sin^2(pi*x/2) * sin^2(pi*y) * (1 + 0.4*y + 0.25*x)
                auto psi_fn = [](double x, double y) {
                    const double sx = std::sin(0.5 * kPi * x);
                    const double sy = std::sin(kPi * y);
                    return 0.20 * (sx * sx) * (sy * sy) * (1.0 + 0.4 * y + 0.25 * x);
                };
                for (auto* d : h.domains)
                {
                    field2&      uf = *h.u_fields[d];
                    field2&      vf = *h.v_fields[d];
                    const double hx = d->get_hx();
                    const double hy = d->get_hy();
                    const double ox = d->get_offset_x();
                    const double oy = d->get_offset_y();
                    for (int i = 0; i < d->get_nx(); ++i)
                    {
                        for (int j = 0; j < d->get_ny(); ++j)
                        {
                            const double x0 = ox + static_cast<double>(i) * hx;
                            const double y0 = oy + static_cast<double>(j) * hy;
                            uf(i, j)        = (psi_fn(x0, y0 + hy) - psi_fn(x0, y0)) / hy;
                            vf(i, j)        = -(psi_fn(x0 + hx, y0) - psi_fn(x0, y0)) / hx;
                        }
                    }
                }
                h.ns_solver->phys_boundary_update();
                h.ns_solver->nondiag_shared_boundary_update();
                h.ns_solver->diag_shared_boundary_update();

                // Schedule: 4 startup steps of 0.5*dt_base (= 2*dt_base), then (n_base_steps - 3) steps of dt_base,
                // then 0.63*dt_base + 0.37*dt_base (= 1*dt_base) -> exact T_end with startup switch + truncated dt_last!
                std::vector<double> step_dts;
                for (int s = 0; s < 4; ++s)
                    step_dts.push_back(dt_startup);
                for (int s = 0; s < n_base_steps - 3; ++s)
                    step_dts.push_back(dt_base);
                step_dts.push_back(0.63 * dt_base);
                step_dts.push_back(0.37 * dt_base);

                Snapshot2D snap;
                double     dt_last    = dt_startup;
                double     max_div_st = 0.0;

                for (double dt_step : step_dts)
                {
                    TimeAdvancingConfig::Get().set_dt(dt_step);
                    h.ns_solver->setTimeStep(dt_step);
                    h.ns_solver->solve_nonnewton();
                    dt_last    = dt_step;
                    max_div_st = std::max(max_div_st, compute_harness_max_div(h));
                }

                // Sanity check CFL/Fo monitor on the active solver
                const FlowStabilityNumbers stab = h.ns_solver->compute_cfl_fo_numbers();
                if (!(stab.max_cfl > 0.0 && std::isfinite(stab.max_cfl) && stab.max_fo > 0.0 &&
                      std::isfinite(stab.max_fo) && stab.max_mu > 0.0))
                {
                    throw std::runtime_error("S6b: invalid CFL/Fo numbers reported by compute_cfl_fo_numbers()");
                }

                snap.max_div = max_div_st;
                snap.dt_last = dt_last;
                for (auto* d : h.domains)
                {
                    snap.u.push_back(*h.u_fields[d]);
                    snap.v.push_back(*h.v_fields[d]);
                    field2 p_phys = *h.p_fields[d];
                    if (!inc_p)
                        p_phys *= (1.0 / dt_last);
                    snap.p.push_back(std::move(p_phys));
                }
                return snap;
            };

            const std::array<int, 3> n_steps = {20, 40, 80}; // dt_base = 0.004, 0.002, 0.001
            const Snapshot2D         ref     = run_carreau_mhd_box(TimeScheme2D::AB3_AB2, true, 640);

            std::array<ErrorNorms2D, 3> err_t3, err_ab2, err_noninc, err_fe;
            double                      max_div_t3  = 0.0;
            double                      max_div_ab2 = 0.0;
            for (int k = 0; k < 3; ++k)
            {
                const Snapshot2D s_t3     = run_carreau_mhd_box(TimeScheme2D::AB3_AB2, true, n_steps[k]);
                const Snapshot2D s_ab2    = run_carreau_mhd_box(TimeScheme2D::AB2, true, n_steps[k]);
                const Snapshot2D s_noninc = run_carreau_mhd_box(TimeScheme2D::AB3_AB2, false, n_steps[k]);
                const Snapshot2D s_fe     = run_carreau_mhd_box(TimeScheme2D::FE, false, n_steps[k]);
                err_t3[k]                 = compute_snapshot_diff(s_t3, ref, true);
                err_ab2[k]                = compute_snapshot_diff(s_ab2, ref, true);
                err_noninc[k]             = compute_snapshot_diff(s_noninc, ref, true);
                err_fe[k]                 = compute_snapshot_diff(s_fe, ref, true);
                max_div_t3                = std::max(max_div_t3, s_t3.max_div);
                max_div_ab2               = std::max(max_div_ab2, s_ab2.max_div);
            }

            const double ord_u_t3     = std::log2(err_t3[1].u_l2 / err_t3[2].u_l2);
            const double ord_v_t3     = std::log2(err_t3[1].v_l2 / err_t3[2].v_l2);
            const double ord_p_l2_t3  = std::log2(err_t3[1].p_l2 / err_t3[2].p_l2);
            const double ord_p_li_t3  = std::log2(err_t3[1].p_linf / err_t3[2].p_linf);
            const double ord_p_int_t3 = std::log2(err_t3[1].p_int_l2 / err_t3[2].p_int_l2);
            const double ord_u_ab2    = std::log2(err_ab2[1].u_l2 / err_ab2[2].u_l2);
            const double ord_v_ab2    = std::log2(err_ab2[1].v_l2 / err_ab2[2].v_l2);
            const double ord_p_l2_ab2 = std::log2(err_ab2[1].p_l2 / err_ab2[2].p_l2);
            const double ord_p_noninc = std::log2(err_noninc[1].p_l2 / err_noninc[2].p_l2);
            const double ord_p_fe     = std::log2(err_fe[1].p_l2 / err_fe[2].p_l2);

            std::cout << "  [INFO] S6b Carreau+MHD 2-dom no-slip box (startup switch + truncated dt_last=0.37*dt_base, T="
                      << T_end << ")\n";
            for (int k = 0; k < 3; ++k)
            {
                const double dt_b = T_end / static_cast<double>(n_steps[k]);
                std::cout << "    dt=" << std::scientific << std::setprecision(4) << dt_b
                          << " | T3(ab3_ab2+inc) u_L2=" << err_t3[k].u_l2 << " v_L2=" << err_t3[k].v_l2
                          << " p_L2=" << err_t3[k].p_l2 << " p_Linf=" << err_t3[k].p_linf
                          << " | ab3_ab2+noninc p_L2=" << err_noninc[k].p_l2
                          << " | FE+noninc p_L2=" << err_fe[k].p_l2 << "\n";
            }
            std::cout << "    T3 orders (dt/2->dt/4): u=" << std::fixed << std::setprecision(3) << ord_u_t3
                      << " v=" << ord_v_t3 << " p_L2=" << ord_p_l2_t3 << " p_Linf=" << ord_p_li_t3
                      << " p_int_L2=" << ord_p_int_t3 << "\n";
            std::cout << "    AB2+inc orders: u=" << ord_u_ab2 << " v=" << ord_v_ab2 << " p_L2=" << ord_p_l2_ab2
                      << " | ab3_ab2+noninc p_L2=" << ord_p_noninc << " | FE+noninc p_L2=" << ord_p_fe << "\n";

            tracker.record("S6b: Carreau+MHD ab3_ab2+inc u order in [1.9,2.1]",
                           ord_u_t3 >= 1.9 && ord_u_t3 <= 2.1,
                           ord_u_t3,
                           2.0);
            tracker.record("S6b: Carreau+MHD ab3_ab2+inc v order in [1.9,2.1]",
                           ord_v_t3 >= 1.9 && ord_v_t3 <= 2.1,
                           ord_v_t3,
                           2.0);
            tracker.record("S6b: Carreau+MHD ab3_ab2+inc p_L2 order >= 1.5",
                           ord_p_l2_t3 >= 1.5,
                           ord_p_l2_t3,
                           1.5);
            tracker.record("S6b: Carreau+MHD ab3_ab2+inc p_int_L2 order >= 1.8",
                           ord_p_int_t3 >= 1.8,
                           ord_p_int_t3,
                           1.8);
            tracker.record("S6b: Carreau+MHD inc p_L2 err << noninc p_L2 err",
                           err_t3[2].p_l2 < 0.25 * err_noninc[2].p_l2,
                           err_t3[2].p_l2 / std::max(err_noninc[2].p_l2, 1.0e-30),
                           0.25);
            tracker.record("S6b: Carreau+MHD ab3_ab2+inc max|div u| < 1e-12", max_div_t3 < 1.0e-12, max_div_t3, 1.0e-12);
            tracker.record("S6b: Carreau+MHD ab2+inc u order in [1.9,2.1]",
                           ord_u_ab2 >= 1.9 && ord_u_ab2 <= 2.1,
                           ord_u_ab2,
                           2.0);
            tracker.record("S6b: Carreau+MHD ab2+inc v order in [1.9,2.1]",
                           ord_v_ab2 >= 1.9 && ord_v_ab2 <= 2.1,
                           ord_v_ab2,
                           2.0);
            tracker.record("S6b: Carreau+MHD ab2+inc p_L2 order >= 1.5",
                           ord_p_l2_ab2 >= 1.5,
                           ord_p_l2_ab2,
                           1.5);
            tracker.record("S6b: Carreau+MHD ab2+inc max|div u| < 1e-12", max_div_ab2 < 1.0e-12, max_div_ab2, 1.0e-12);
        }

        // -----------------------------------------------------------------
        // S6c: 1-Domain vs 1x2 Seam Equivalence for ab3_ab2 + inc (Bz=0 & Bz=1)
        // -----------------------------------------------------------------
        auto run_seam_equiv = [&](double bz_val, int corr_iter_val, const std::string& tag, double tol) {
            const int N    = 16;
            const int nx_l = 8;
            const int nx_r = 8;
            configure_physics(cp, enable_mhd, 10.0, 0.0, 1.0, bz_val);
            TimeAdvancingConfig::Get().set_dt(2.0e-4);
            TimeAdvancingConfig::Get().set_corr_iter(corr_iter_val);

            auto setup_box = [&](MultiDomainHarness& h, bool split) {
                if (!split)
                {
                    auto* S = h.add_domain(N, N, 1.0, 1.0, "S");
                    h.geometry.add_domain(S);
                    h.geometry.axis(S, LocationType::XNegative);
                    h.geometry.axis(S, LocationType::YNegative);
                }
                else
                {
                    auto* L = h.add_domain(nx_l, N, 0.5, 1.0, "L");
                    auto* R = h.add_domain(nx_r, N, 0.5, 1.0, "R");
                    h.geometry.connect(L, LocationType::XPositive, R);
                    h.geometry.axis(L, LocationType::XNegative);
                    h.geometry.axis(L, LocationType::YNegative);
                }
                h.finalize_geometry_and_fields();
                for (auto* d : h.domains)
                {
                    for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                    {
                        if (h.is_adjacent(d, loc))
                            continue;
                        set_dirichlet(h.u_var, d, loc, (loc == LocationType::YPositive) ? 1.0 : 0.0);
                        set_dirichlet(h.v_var, d, loc, 0.0);
                        set_neumann(h.p_var, d, loc, 0.0);
                        set_neumann(h.phi_var, d, loc, 0.0);
                    }
                }
                h.clear_all(0.0);
                h.init_solvers(enable_mhd, 1.0e-14);
                h.ns_solver->set_time_scheme(TimeScheme2D::AB3_AB2);
                h.ns_solver->set_incremental_pressure(true);
                h.populate_velocity(SquareField::u, SquareField::v);
                h.ns_solver->phys_boundary_update();
                h.ns_solver->nondiag_shared_boundary_update();
                h.ns_solver->diag_shared_boundary_update();
            };

            MultiDomainHarness h1, h2;
            setup_box(h1, false);
            setup_box(h2, true);

            const std::array<double, 8> step_dts = {1.0e-4, 1.0e-4, 2.0e-4, 2.0e-4, 2.0e-4, 2.0e-4, 2.0e-4, 1.3e-4};
            for (double dt_s : step_dts)
            {
                TimeAdvancingConfig::Get().set_dt(dt_s);
                h1.ns_solver->setTimeStep(dt_s);
                h2.ns_solver->setTimeStep(dt_s);
                h1.ns_solver->solve_nonnewton();
                h2.ns_solver->solve_nonnewton();
            }

            const field2& u_S = *h1.u_fields[h1.domains[0]];
            const field2& v_S = *h1.v_fields[h1.domains[0]];
            const field2& p_S = *h1.p_fields[h1.domains[0]];
            const field2& u_L = *h2.u_fields[h2.domains[0]];
            const field2& v_L = *h2.v_fields[h2.domains[0]];
            const field2& p_L = *h2.p_fields[h2.domains[0]];
            const field2& u_R = *h2.u_fields[h2.domains[1]];
            const field2& v_R = *h2.v_fields[h2.domains[1]];
            const field2& p_R = *h2.p_fields[h2.domains[1]];

            double max_du = 0.0, max_dv = 0.0, max_dp = 0.0;
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                {
                    max_du = std::max(max_du, std::abs(((i < nx_l) ? u_L(i, j) : u_R(i - nx_l, j)) - u_S(i, j)));
                    max_dv = std::max(max_dv, std::abs(((i < nx_l) ? v_L(i, j) : v_R(i - nx_l, j)) - v_S(i, j)));
                    max_dp = std::max(max_dp, std::abs(((i < nx_l) ? p_L(i, j) : p_R(i - nx_l, j)) - p_S(i, j)));
                }
            }
            tracker.record("S6c: " + tag + " 1x2 vs 1-dom max|du|", max_du <= tol, max_du, tol);
            tracker.record("S6c: " + tag + " 1x2 vs 1-dom max|dv|", max_dv <= tol, max_dv, tol);
            tracker.record("S6c: " + tag + " 1x2 vs 1-dom max|dp|", max_dp <= tol, max_dp, tol);
        };

        run_seam_equiv(0.0, 1, "ab3_ab2+inc Bz=0 corr=1", 1.0e-10);
        if (enable_mhd)
            run_seam_equiv(1.0, 2, "ab3_ab2+inc Bz=1 corr=2", 1.0e-7);
    }
    void run_suite_7_domain_order(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 7: Cross-slot domain-order invariance ===\n";
        configure_physics(cp, enable_mhd, 10.0, 0.0, 1.0, 0.0);
        TimeAdvancingConfig::Get().set_dt(1.0e-4);
        TimeAdvancingConfig::Get().set_corr_iter(1);

        for (TimeScheme2D scheme : {TimeScheme2D::FE, TimeScheme2D::AB3_AB2})
        {
            auto  reference = build_cross5_physical_bc(16, enable_mhd);
            auto  reordered = build_cross5_physical_bc(16, enable_mhd);
            auto& a         = *reference.h;
            auto& b         = *reordered.h;
            std::reverse(b.geometry.domains.begin(), b.geometry.domains.end());
            // Keep the same Poisson tree: only the NS domain traversal changes.
            b.ns_solver.reset(new ConcatNSSolver2D(&b.u_var, &b.v_var, &b.p_var, b.p_solver.get()));
            b.ns_solver->init_nonnewton(
                &b.mu_var, &b.tau_xx_var, &b.tau_yy_var, &b.tau_xy_var, enable_mhd ? &b.phi_var : nullptr);
            for (auto* h : {&a, &b})
            {
                h->clear_all(0.0);
                h->ns_solver->set_time_scheme(scheme);
                h->ns_solver->set_incremental_pressure(scheme != TimeScheme2D::FE);
                h->ns_solver->setTimeStep(1.0e-4);
                h->ns_solver->phys_boundary_update();
                h->ns_solver->nondiag_shared_boundary_update();
                h->ns_solver->diag_shared_boundary_update();
            }
            double max_fields  = 0.0;
            double max_corners = 0.0;
            for (int step = 0; step < 10; ++step)
            {
                a.ns_solver->solve_nonnewton();
                b.ns_solver->solve_nonnewton();
                for (std::size_t k = 0; k < a.domains.size(); ++k)
                {
                    auto*                            da = a.domains[k];
                    auto*                            db = b.domains[k];
                    const std::array<Variable2D*, 7> av = {
                        &a.u_var, &a.v_var, &a.p_var, &a.mu_var, &a.tau_xx_var, &a.tau_yy_var, &a.tau_xy_var};
                    const std::array<Variable2D*, 7> bv = {
                        &b.u_var, &b.v_var, &b.p_var, &b.mu_var, &b.tau_xx_var, &b.tau_yy_var, &b.tau_xy_var};
                    for (std::size_t q = 0; q < av.size(); ++q)
                    {
                        const field2& fa = *av[q]->field_map.at(da);
                        const field2& fb = *bv[q]->field_map.at(db);
                        for (int i = 0; i < fa.get_size_n(); ++i)
                            max_fields = std::max(max_fields, std::abs(fa.value[i] - fb.value[i]));
                    }
                    max_corners =
                        std::max(max_corners,
                                 std::abs(a.u_var.xpos_yneg_corner_map.at(da) - b.u_var.xpos_yneg_corner_map.at(db)));
                    max_corners =
                        std::max(max_corners,
                                 std::abs(a.v_var.xneg_ypos_corner_map.at(da) - b.v_var.xneg_ypos_corner_map.at(db)));
                }
            }
            const std::string label = "S7: " + time_scheme_2d_name(scheme);
            tracker.record(label + " reversed order physical fields", max_fields <= 1.0e-12, max_fields, 1.0e-12);
            tracker.record(label + " reversed order shared corners", max_corners <= 1.0e-12, max_corners, 1.0e-12);
        }
    }
    void run_suite_8_output_state(const CarreauParams& cp, bool enable_mhd, CheckTracker& tracker)
    {
        std::cout << "\n=== Suite 8: Current derived output and unchanged integration state ===\n";
        auto state = [](MultiDomainHarness& h) {
            std::vector<double> values;
            for (auto* variable :
                 {&h.u_var, &h.v_var, &h.p_var, &h.mu_var, &h.tau_xx_var, &h.tau_yy_var, &h.tau_xy_var, &h.phi_var})
                for (auto* domain : h.domains)
                {
                    const auto& field = *variable->field_map.at(domain);
                    values.insert(values.end(), field.value, field.value + field.get_size_n());
                }
            for (auto* domain : h.domains)
                for (auto loc : {LocationType::XNegative,
                                 LocationType::XPositive,
                                 LocationType::YNegative,
                                 LocationType::YPositive})
                {
                    const int   n      = (loc == LocationType::XNegative || loc == LocationType::XPositive) ?
                                             domain->get_ny() :
                                             domain->get_nx();
                    const auto* buffer = h.phi_var.buffer_map.at(domain).at(loc);
                    values.insert(values.end(), buffer, buffer + n);
                }
            return values;
        };
        auto field_error = [](const field2& a, const field2& b) {
            double error = 0.0;
            for (int i = 0; i < a.get_size_n(); ++i)
            {
                const double difference = std::abs(a.value[i] - b.value[i]);
                if (!std::isfinite(difference))
                    return std::numeric_limits<double>::infinity();
                error = std::max(error, difference);
            }
            return error;
        };
        // One global constant is the only gauge freedom of the connected,
        // all-Neumann potential problem (all fixture cells have equal volume).
        auto phi_error = [](MultiDomainHarness& a, MultiDomainHarness& b) {
            double      mean_difference = 0.0;
            std::size_t count           = 0;
            for (std::size_t k = 0; k < a.domains.size(); ++k)
            {
                const auto& fa = *a.phi_fields.at(a.domains[k]);
                const auto& fb = *b.phi_fields.at(b.domains[k]);
                for (int i = 0; i < fa.get_size_n(); ++i)
                    mean_difference += fa.value[i] - fb.value[i];
                count += fa.get_size_n();
            }
            mean_difference /= static_cast<double>(count);
            double error = 0.0;
            for (std::size_t k = 0; k < a.domains.size(); ++k)
            {
                const auto& fa = *a.phi_fields.at(a.domains[k]);
                const auto& fb = *b.phi_fields.at(b.domains[k]);
                for (int i = 0; i < fa.get_size_n(); ++i)
                {
                    const double difference = std::abs(fa.value[i] - fb.value[i] - mean_difference);
                    if (!std::isfinite(difference))
                        return std::numeric_limits<double>::infinity();
                    error = std::max(error, difference);
                }
            }
            return error;
        };
        auto run_case = [&](TimeScheme2D scheme, double alpha, double bz, bool enable_sfd) {
            configure_physics(cp, enable_mhd, 10.0, 0.0, bz == 0.0 ? 1.0 : 0.0, bz);
            PhysicsConfig::Get().set_viscosity_relax_alpha(alpha);
            TimeAdvancingConfig::Get().set_dt(1.0e-4);
            TimeAdvancingConfig::Get().set_corr_iter(1);
            auto quiet     = build_cross5_physical_bc(12, enable_mhd, 1.0, true);
            auto observed  = build_cross5_physical_bc(12, enable_mhd, 1.0, true);
            auto reference = build_cross5_physical_bc(12, enable_mhd, 1.0, true);
            for (auto* h : {quiet.h.get(), observed.h.get(), reference.h.get()})
            {
                h->clear_all(0.0);
                h->ns_solver->set_time_scheme(scheme);
                h->ns_solver->set_incremental_pressure(scheme != TimeScheme2D::FE);
                h->ns_solver->setTimeStep(1.0e-4);
                h->ns_solver->phys_boundary_update();
                h->ns_solver->nondiag_shared_boundary_update();
                h->ns_solver->diag_shared_boundary_update();
            }
            if (enable_sfd)
                for (auto* h : {quiet.h.get(), observed.h.get()})
                    h->ns_solver->init_sfd(SFDConfig {true, 5.0, 0.1});

            // This oracle owns separate fields/Poisson workspaces, never calls
            // the output helper, and evaluates the constitutive law at alpha=1.
            std::unique_ptr<MHDModule2D> reference_mhd;
            if (bz != 0.0)
            {
                reference_mhd = std::make_unique<MHDModule2D>(&reference.h->u_var, &reference.h->v_var);
                reference_mhd->init(&reference.h->phi_var);
            }
            auto recompute_current = [&] {
                for (std::size_t k = 0; k < observed.h->domains.size(); ++k)
                {
                    auto* src                      = observed.h->domains[k];
                    auto* dst                      = reference.h->domains[k];
                    *reference.h->u_fields.at(dst) = *observed.h->u_fields.at(src);
                    *reference.h->v_fields.at(dst) = *observed.h->v_fields.at(src);
                }
                PhysicsConfig::Get().set_viscosity_relax_alpha(1.0);
                reference.h->run_nonnewton_operator_pass();
                PhysicsConfig::Get().set_viscosity_relax_alpha(alpha);
                if (reference_mhd)
                    reference_mhd->solveElectricPotential();
            };
            bool                  normal_unchanged  = true;
            bool                  finite_output     = true;
            double                mu_change         = 0.0;
            double                current_phi_error = 0.0;
            double                stale_phi_change  = 0.0;
            std::array<double, 4> constitutive_error {};
            auto                  check_output = [&] {
                const auto output = state(*observed.h);
                finite_output     = finite_output &&
                                std::all_of(output.begin(), output.end(), [](double x) { return std::isfinite(x); });
                const std::array<Variable2D*, 4> actual = {
                    &observed.h->mu_var, &observed.h->tau_xx_var, &observed.h->tau_yy_var, &observed.h->tau_xy_var};
                const std::array<Variable2D*, 4> expected = {
                    &reference.h->mu_var, &reference.h->tau_xx_var, &reference.h->tau_yy_var, &reference.h->tau_xy_var};
                for (std::size_t k = 0; k < observed.h->domains.size(); ++k)
                {
                    for (std::size_t q = 0; q < actual.size(); ++q)
                        constitutive_error[q] =
                            std::max(constitutive_error[q],
                                     field_error(*actual[q]->field_map.at(observed.h->domains[k]),
                                                 *expected[q]->field_map.at(reference.h->domains[k])));
                    mu_change = std::max(mu_change,
                                         field_error(*observed.h->mu_fields.at(observed.h->domains[k]),
                                                     *quiet.h->mu_fields.at(quiet.h->domains[k])));
                }
                if (bz != 0.0)
                {
                    current_phi_error = std::max(current_phi_error, phi_error(*observed.h, *reference.h));
                    stale_phi_change = std::max(stale_phi_change, phi_error(*observed.h, *quiet.h));
                }
            };
            for (int step = 0; step < 10; ++step)
            {
                quiet.h->ns_solver->solve_nonnewton();
                observed.h->ns_solver->solve_nonnewton();
                recompute_current();
                const auto before = state(*observed.h);
                with_current_derived_fields(
                    *observed.h->ns_solver, enable_mhd ? &observed.h->phi_var : nullptr, check_output);
                normal_unchanged =
                    normal_unchanged && before == state(*observed.h) && state(*quiet.h) == state(*observed.h);
            }
            // Verify current fields inside the failing writer as well as
            // exact restoration and the subsequent multistep/SFD trajectory.
            recompute_current();
            const auto before     = state(*observed.h);
            bool       propagated = false;
            try
            {
                with_current_derived_fields(*observed.h->ns_solver, enable_mhd ? &observed.h->phi_var : nullptr, [&] {
                    check_output();
                    throw std::runtime_error("expected output failure");
                });
            }
            catch (const std::runtime_error& ex)
            {
                propagated = std::string(ex.what()) == "expected output failure";
            }
            const bool exception_unchanged =
                propagated && before == state(*observed.h) && state(*quiet.h) == state(*observed.h);
            bool continued_unchanged = true;
            for (int step = 0; step < 3; ++step)
            {
                quiet.h->ns_solver->solve_nonnewton();
                observed.h->ns_solver->solve_nonnewton();
                continued_unchanged = continued_unchanged && state(*quiet.h) == state(*observed.h);
            }
            const std::string label = "S8: " + time_scheme_2d_name(scheme) + " alpha=" + std::to_string(alpha) +
                                      " Bz=" + std::to_string(bz) + (enable_sfd ? " SFD" : "");
            tracker.record(label + " normal output exact state", normal_unchanged, normal_unchanged ? 0.0 : 1.0, 0.0);
            tracker.record(label + " exception exact state", exception_unchanged, exception_unchanged ? 0.0 : 1.0, 0.0);
            tracker.record(
                label + " continued exact trajectory", continued_unchanged, continued_unchanged ? 0.0 : 1.0, 0.0);
            tracker.record(label + " finite, refreshed mu", finite_output && mu_change > 1.0e-8, mu_change, 1.0e-8);
            const std::array<std::string, 4> names = {"mu", "tau_xx", "tau_yy", "tau_xy"};
            for (std::size_t q = 0; q < names.size(); ++q)
                tracker.record(label + " current-velocity " + names[q],
                               constitutive_error[q] <= 1.0e-12,
                               constitutive_error[q],
                               1.0e-12);
            if (bz != 0.0)
            {
                tracker.record(label + " current-velocity phi modulo gauge",
                               current_phi_error <= 1.0e-12,
                               current_phi_error,
                               1.0e-12);
                tracker.record(
                    label + " refreshed phi modulo gauge", stale_phi_change > 1.0e-6, stale_phi_change, 1.0e-6);
            }
        };
        for (TimeScheme2D scheme : {TimeScheme2D::FE, TimeScheme2D::AB3_AB2})
            for (double alpha : {1.0, 0.3})
                for (double bz : {0.0, 1.0})
                    if (bz == 0.0 || enable_mhd)
                        run_case(scheme, alpha, bz, false);
        for (double bz : {0.0, 1.0})
            if (bz == 0.0 || enable_mhd)
                run_case(TimeScheme2D::AB3_AB2, 1.0, bz, true);
        PhysicsConfig::Get().set_viscosity_relax_alpha(1.0);
    }
} // namespace

int main(int argc, char* argv[])
{
    try
    {
        bool enable_mhd = true;
        for (int i = 1; i < argc; ++i)
        {
            if (std::string(argv[i]) == "--no-mhd")
                enable_mhd = false;
        }

        CarreauParams cp;
        CheckTracker  tracker;

        run_suite_1_vertical_seam(cp, enable_mhd, tracker);
        run_suite_2_horizontal_seam(cp, enable_mhd, tracker);
        run_suite_3_cross5(cp, enable_mhd, tracker);
        run_suite_4_quarter_cross(cp, enable_mhd, tracker);
        run_suite_5_mhd_and_corr_iter(cp, enable_mhd, tracker);
        run_suite_6_time_integration_and_ipc(cp, enable_mhd, tracker);
        run_suite_7_domain_order(cp, enable_mhd, tracker);
        run_suite_8_output_state(cp, enable_mhd, tracker);

        std::cout << "\n============================================================\n";
        std::cout << "Summary: " << (tracker.total - tracker.failed) << "/" << tracker.total << " checks PASSED";
        if (tracker.failed > 0)
            std::cout << " (" << tracker.failed << " FAILED)";
        std::cout << "\n============================================================\n";

        return tracker.failed == 0 ? 0 : 1;
    }
    catch (const std::exception& ex)
    {
        std::cerr << "[ERROR] Unhandled exception: " << ex.what() << "\n";
        return 2;
    }
}
