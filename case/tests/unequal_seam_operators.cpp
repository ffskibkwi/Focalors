#include "base/config.h"
#include "base/domain/domain2d.h"
#include "base/domain/domain3d.h"
#include "base/domain/geometry2d.h"
#include "base/domain/geometry3d.h"
#include "base/domain/variable2d.h"
#include "base/domain/variable3d.h"
#include "base/field/field2.h"
#include "base/field/field3.h"
#include "base/location_boundary.h"
#include "io/stat.h"
#include "ns/boundary_2d_utils.h"
#include "ns/mhd_module_2d_mac.h"
#include "ns/ns_solver2d.h"
#include "ns/ns_solver3d.h"
#include "ns/physical_pe_solver2d.h"
#include "ns/physical_pe_solver3d.h"
#include "ns/scalar_solver2d.h"
#include "ns/scalar_solver3d.h"
#include "pe/concat/concat_solver2d.h"
#include "pe/concat/concat_solver3d.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
    int g_total_checks  = 0;
    int g_failed_checks = 0;

    void check_le(const std::string& label, double val, double tol)
    {
        ++g_total_checks;
        const bool ok = std::isfinite(val) && (val <= tol);
        std::cout << (ok ? "[PASS] " : "[FAIL] ") << label << ": val=" << std::scientific << std::setprecision(4)
                  << val << " (tol=" << tol << ")" << std::defaultfloat << std::endl;
        if (!ok)
            ++g_failed_checks;
    }

    void set_dirichlet_val_2d(Variable2D& var, Domain2DUniform* d, LocationType loc, double val)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
        var.set_boundary_value(d, loc, val);
        var.has_boundary_value_map[d][loc] = true;
    }

    void set_neumann_val_2d(Variable2D& var, Domain2DUniform* d, LocationType loc, double val)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
        var.set_boundary_value(d, loc, val);
        var.has_boundary_value_map[d][loc] = true;
    }

    void set_dirichlet_val_3d(Variable3D& var, Domain3DUniform* d, LocationType loc, double val)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
        var.set_boundary_value(d, loc, val);
        var.has_boundary_value_map[d][loc] = true;
    }

    // Set exact Dirichlet boundary values on a 2D face from an analytical function f(x, y).
    template <typename Func>
    void set_dirichlet_func_2d(Variable2D& var, Domain2DUniform* d, LocationType loc, Func fn)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
        var.set_boundary_value(d, loc, 0.0);
        var.has_boundary_value_map[d][loc] = true;

        const int    nx = d->get_nx();
        const int    ny = d->get_ny();
        const double hx = d->get_hx();
        const double hy = d->get_hy();
        const double x0 = d->get_offset_x();
        const double y0 = d->get_offset_y();

        double* arr = var.boundary_value_map[d][loc];
        if (loc == LocationType::XNegative || loc == LocationType::XPositive)
        {
            const double x = (loc == LocationType::XNegative) ? x0 : (x0 + d->get_lx());
            for (int j = 0; j < ny; ++j)
            {
                const double y = (var.position_type == VariablePositionType::YFace) ? (y0 + j * hy) :
                                                                                       (y0 + (j + 0.5) * hy);
                arr[j]         = fn(x, y);
            }
        }
        else
        {
            const double y = (loc == LocationType::YNegative) ? y0 : (y0 + d->get_ly());
            for (int i = 0; i < nx; ++i)
            {
                const double x = (var.position_type == VariablePositionType::XFace) ? (x0 + i * hx) :
                                                                                       (x0 + (i + 0.5) * hx);
                arr[i]         = fn(x, y);
            }
        }
    }

    template <typename Func>
    void set_dirichlet_func_3d(Variable3D& var, Domain3DUniform* d, LocationType loc, Func fn)
    {
        var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
        var.set_boundary_value(d, loc, 0.0);
        var.has_boundary_value_map[d][loc] = true;

        const int    nx = d->get_nx();
        const int    ny = d->get_ny();
        const int    nz = d->get_nz();
        const double hx = d->get_hx();
        const double hy = d->get_hy();
        const double hz = d->get_hz();
        const double x0 = d->get_offset_x();
        const double y0 = d->get_offset_y();
        const double z0 = d->get_offset_z();

        field2& b = *var.boundary_value_map[d][loc];
        if (loc == LocationType::XNegative || loc == LocationType::XPositive)
        {
            const double x = (loc == LocationType::XNegative) ? x0 : (x0 + d->get_lx());
            for (int j = 0; j < ny; ++j)
            {
                const double y = (var.position_type == VariablePositionType::YFace) ? (y0 + j * hy) :
                                                                                       (y0 + (j + 0.5) * hy);
                for (int k = 0; k < nz; ++k)
                {
                    const double z = (var.position_type == VariablePositionType::ZFace) ? (z0 + k * hz) :
                                                                                           (z0 + (k + 0.5) * hz);
                    b(j, k)        = fn(x, y, z);
                }
            }
        }
        else if (loc == LocationType::YNegative || loc == LocationType::YPositive)
        {
            const double y = (loc == LocationType::YNegative) ? y0 : (y0 + d->get_ly());
            for (int i = 0; i < nx; ++i)
            {
                const double x = (var.position_type == VariablePositionType::XFace) ? (x0 + i * hx) :
                                                                                       (x0 + (i + 0.5) * hx);
                for (int k = 0; k < nz; ++k)
                {
                    const double z = (var.position_type == VariablePositionType::ZFace) ? (z0 + k * hz) :
                                                                                           (z0 + (k + 0.5) * hz);
                    b(i, k)        = fn(x, y, z);
                }
            }
        }
        else
        {
            const double z = (loc == LocationType::ZNegative) ? z0 : (z0 + d->get_lz());
            for (int i = 0; i < nx; ++i)
            {
                const double x = (var.position_type == VariablePositionType::XFace) ? (x0 + i * hx) :
                                                                                       (x0 + (i + 0.5) * hx);
                for (int j = 0; j < ny; ++j)
                {
                    const double y = (var.position_type == VariablePositionType::YFace) ? (y0 + j * hy) :
                                                                                           (y0 + (j + 0.5) * hy);
                    b(i, j)        = fn(x, y, z);
                }
            }
        }
    }

    template <typename FuncU, typename FuncV>
    void populate_uv_2d(Domain2DUniform* d, field2& u, field2& v, FuncU fu, FuncV fv)
    {
        const int    nx = d->get_nx();
        const int    ny = d->get_ny();
        const double hx = d->get_hx();
        const double hy = d->get_hy();
        const double x0 = d->get_offset_x();
        const double y0 = d->get_offset_y();
        for (int i = 0; i < nx; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                u(i, j) = fu(x0 + i * hx, y0 + (j + 0.5) * hy);
                v(i, j) = fv(x0 + (i + 0.5) * hx, y0 + j * hy);
            }
        }
    }

    template <typename FuncU, typename FuncV, typename FuncW>
    void populate_uvw_3d(Domain3DUniform* d, field3& u, field3& v, field3& w, FuncU fu, FuncV fv, FuncW fw)
    {
        const int    nx = d->get_nx();
        const int    ny = d->get_ny();
        const int    nz = d->get_nz();
        const double hx = d->get_hx();
        const double hy = d->get_hy();
        const double hz = d->get_hz();
        const double x0 = d->get_offset_x();
        const double y0 = d->get_offset_y();
        const double z0 = d->get_offset_z();
        for (int i = 0; i < nx; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                for (int k = 0; k < nz; ++k)
                {
                    u(i, j, k) = fu(x0 + i * hx, y0 + (j + 0.5) * hy, z0 + (k + 0.5) * hz);
                    v(i, j, k) = fv(x0 + (i + 0.5) * hx, y0 + j * hy, z0 + (k + 0.5) * hz);
                    w(i, j, k) = fw(x0 + (i + 0.5) * hx, y0 + (j + 0.5) * hy, z0 + k * hz);
                }
            }
        }
    }

    // =========================================================================
    // Suite 1: 2D Non-Newtonian Unequal-Step Seam Operators
    // =========================================================================
    void test_suite1_nonnewton_2d()
    {
        std::cout << "\n=== Suite 1: 2D Non-Newtonian Unequal-Step Seam ===\n";

        auto& phy  = PhysicsConfig::Get();
        auto& time = TimeAdvancingConfig::Get();

        // Carreau model (dimensionless off -> mu directly in solver units)
        phy.set_model_type(2);
        phy.set_carreau(0.056, 0.00345, 2.0, 3.313, 0.3568);
        phy.use_dimensionless_viscosity = false;
        phy.gamma_ref                   = 1.0;
        phy.viscosity_relax_alpha       = 1.0;
        phy.set_Re(50.0);
        phy.set_enable_mhd(false);
        phy.set_Ha(0.0);
        phy.set_magnetic_field(0.0, 0.0, 0.0);
        time.set_dt(1.0e-4);
        time.set_corr_iter(1);

        auto eval_carreau = [&](double gdot) {
            return phy.mu_inf + (phy.mu_0 - phy.mu_inf) * std::pow(1.0 + std::pow(phy.lambda * gdot, phy.a),
                                                                   (phy.n - 1.0) / phy.a);
        };

        // 1a: X-seam at x = 1.0 with hx_L = 0.05, hx_R = 0.025 (non-zero offset exercises corner hash key!)
        {
            Geometry2D      geo;
            Domain2DUniform D0(20, 12, 1.0, 0.6, "D0"); // hx=0.05, offset=(0,0)
            Domain2DUniform D1(20, 12, 0.5, 0.6, "D1"); // hx=0.025, offset=(1.0,0)
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), mu("mu"), txx("txx"), tyy("tyy"), txy("txy");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            mu.set_geometry(geo);
            txx.set_geometry(geo);
            tyy.set_geometry(geo);
            txy.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1, mu0, mu1, txx0, txx1, tyy0, tyy1, txy0, txy1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            mu.set_corner_field(&D0, mu0);
            mu.set_corner_field(&D1, mu1);
            txx.set_center_field(&D0, txx0);
            txx.set_center_field(&D1, txx1);
            tyy.set_center_field(&D0, tyy0);
            tyy.set_center_field(&D1, tyy1);
            txy.set_corner_field(&D0, txy0);
            txy.set_corner_field(&D1, txy1);

            auto fu = [](double x, double y) { return 0.3 + 0.7 * x + 1.2 * y; };
            auto fv = [](double x, double y) { return -0.4 + 0.9 * x - 0.7 * y; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.init_nonnewton(&mu, &txx, &tyy, &txy, nullptr);

            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();
            ns.viscosity_update();

            // Check corner hash key averaging across unequal hx seam: perturb before averaging to prove collision works
            const double gdot_exact = std::sqrt(2.0 * (0.7 * 0.7 + (-0.7) * (-0.7)) + (1.2 + 0.9) * (1.2 + 0.9));
            const double mu_exact   = eval_carreau(gdot_exact);
            const double txy_exact  = mu_exact * (1.2 + 0.9);

            double max_mu_seam_err = 0.0;
            for (int j = 1; j < 12; ++j)
            {
                max_mu_seam_err = std::max(max_mu_seam_err, std::abs(mu0(20, j) - mu_exact));
                max_mu_seam_err = std::max(max_mu_seam_err, std::abs(mu1(0, j) - mu_exact));
            }
            check_le("S1a-X: viscosity_update exact on unequal X-seam", max_mu_seam_err, 1.0e-12);

            // Perturb opposite signs on shared seam nodes and confirm mu_shared_boundary_field_update averages them
            mu0(20, 5) = mu_exact + 0.01;
            mu1(0, 5)  = mu_exact - 0.01;
            ns.mu_shared_boundary_field_update();
            const double avg_err = std::max(std::abs(mu0(20, 5) - mu_exact), std::abs(mu1(0, 5) - mu_exact));
            check_le("S1a-X: shared_corner_field_average_update unequal X-seam", avg_err, 1.0e-14);

            ns.stress_update();
            ns.tau_xy_shared_boundary_field_update();
            double max_txy_err = 0.0;
            for (int j = 1; j < 12; ++j)
            {
                max_txy_err = std::max(max_txy_err, std::abs(txy0(20, j) - txy_exact));
                max_txy_err = std::max(max_txy_err, std::abs(txy1(0, j) - txy_exact));
            }
            check_le("S1a-X: stress_update tau_xy exact on unequal X-seam", max_txy_err, 1.0e-12);

            // Also run 3 steps of AB3_AB2 + IPC (step 3 exercises hot_ab3_inc + stress_update_boundary_strip)
            // on a steady periodic Couette shear u(x,y) = 1 + 2y, v = 0 across the unequal X-seam.
            {
                auto fu_c = [](double, double y) { return 1.0 + 2.0 * y; };
                auto fv_c = [](double, double) { return 0.0; };
                u.set_boundary_type(&D0, LocationType::XNegative, PDEBoundaryType::Periodic);
                u.set_boundary_type(&D1, LocationType::XPositive, PDEBoundaryType::Periodic);
                v.set_boundary_type(&D0, LocationType::XNegative, PDEBoundaryType::Periodic);
                v.set_boundary_type(&D1, LocationType::XPositive, PDEBoundaryType::Periodic);
                p.set_boundary_type(&D0, LocationType::XNegative, PDEBoundaryType::Periodic);
                p.set_boundary_type(&D1, LocationType::XPositive, PDEBoundaryType::Periodic);
                for (auto* d : geo.domains)
                {
                    set_dirichlet_func_2d(u, d, LocationType::YNegative, fu_c);
                    set_dirichlet_func_2d(u, d, LocationType::YPositive, fu_c);
                    set_dirichlet_func_2d(v, d, LocationType::YNegative, fv_c);
                    set_dirichlet_func_2d(v, d, LocationType::YPositive, fv_c);
                    set_neumann_val_2d(p, d, LocationType::YNegative, 0.0);
                    set_neumann_val_2d(p, d, LocationType::YPositive, 0.0);
                }
                populate_uv_2d(&D0, u0, v0, fu_c, fv_c);
                populate_uv_2d(&D1, u1, v1, fu_c, fv_c);
                p0.clear(0.0);
                p1.clear(0.0);

                ConcatPoissonSolver2D p_solver_c(&p);
                ConcatNSSolver2D      ns_c(&u, &v, &p, &p_solver_c);
                ns_c.set_time_scheme(TimeScheme2D::AB3_AB2);
                ns_c.set_incremental_pressure(true);
                ns_c.init_nonnewton(&mu, &txx, &tyy, &txy, nullptr);
                ns_c.phys_boundary_update();
                ns_c.nondiag_shared_boundary_update();
                ns_c.diag_shared_boundary_update();
                for (int st = 0; st < 4; ++st)
                    ns_c.solve_nonnewton();

                const double mu_couette  = eval_carreau(2.0);
                const double txy_couette = mu_couette * 2.0;
                double       max_u_err   = 0.0;
                double       max_txy_c   = 0.0;
                for (int j = 0; j < 12; ++j)
                {
                    const double y_c = (j + 0.5) * D1.get_hy();
                    max_u_err        = std::max(max_u_err, std::abs(u1(0, j) - fu_c(0.0, y_c)));
                    max_txy_c        = std::max(max_txy_c, std::abs(txy1(0, j) - txy_couette));
                }
                check_le("S1a-X: AB3_AB2+IPC 4-step Couette u exact on unequal X-seam", max_u_err, 1.0e-11);
                check_le("S1a-X: AB3_AB2+IPC stress_update_boundary_strip tau_xy exact", max_txy_c, 1.0e-11);
            }
        }

        // 1b: Y-seam at y = 1.0 with hy_B = 0.05, hy_T = 0.025
        {
            Geometry2D      geo;
            Domain2DUniform D0(12, 20, 0.6, 1.0, "D0"); // hy=0.05, offset=(0,0)
            Domain2DUniform D1(12, 20, 0.6, 0.5, "D1"); // hy=0.025, offset=(0,1.0)
            geo.connect(&D0, LocationType::YPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), mu("mu"), txx("txx"), tyy("tyy"), txy("txy");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            mu.set_geometry(geo);
            txx.set_geometry(geo);
            tyy.set_geometry(geo);
            txy.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1, mu0, mu1, txx0, txx1, tyy0, tyy1, txy0, txy1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            mu.set_corner_field(&D0, mu0);
            mu.set_corner_field(&D1, mu1);
            txx.set_center_field(&D0, txx0);
            txx.set_center_field(&D1, txx1);
            tyy.set_center_field(&D0, tyy0);
            tyy.set_center_field(&D1, tyy1);
            txy.set_corner_field(&D0, txy0);
            txy.set_corner_field(&D1, txy1);

            auto fu = [](double x, double y) { return 0.3 + 0.7 * x + 1.2 * y; };
            auto fv = [](double x, double y) { return -0.4 + 0.9 * x - 0.7 * y; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.init_nonnewton(&mu, &txx, &tyy, &txy, nullptr);

            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();
            ns.viscosity_update();
            ns.mu_shared_boundary_field_update();
            ns.stress_update();
            ns.tau_xy_shared_boundary_field_update();

            const double gdot_exact = std::sqrt(2.0 * (0.7 * 0.7 + (-0.7) * (-0.7)) + (1.2 + 0.9) * (1.2 + 0.9));
            const double mu_exact   = eval_carreau(gdot_exact);
            const double txy_exact  = mu_exact * (1.2 + 0.9);

            double max_mu_err = 0.0, max_txy_err = 0.0;
            for (int i = 1; i < 12; ++i)
            {
                max_mu_err  = std::max(max_mu_err, std::abs(mu0(i, 20) - mu_exact));
                max_mu_err  = std::max(max_mu_err, std::abs(mu1(i, 0) - mu_exact));
                max_txy_err = std::max(max_txy_err, std::abs(txy0(i, 20) - txy_exact));
                max_txy_err = std::max(max_txy_err, std::abs(txy1(i, 0) - txy_exact));
            }
            check_le("S1b-Y: viscosity_update exact on unequal Y-seam", max_mu_err, 1.0e-12);
            check_le("S1b-Y: stress_update tau_xy exact on unequal Y-seam", max_txy_err, 1.0e-12);
        }

        // 1c: Non-Newtonian predictor normal convection + Bz==0 linear jz interpolation (FE + MHDModule2D + AB3_AB2)
        {
            phy.set_model_type(2);
            phy.set_carreau(0.25, 0.25, 2.0, 1.0, 1.0);
            phy.use_dimensionless_viscosity = false;
            phy.gamma_ref                   = 1.0;
            phy.set_Re(10.0);
            phy.set_enable_mhd(true);
            phy.set_Ha(20.0);
            phy.set_magnetic_field(0.0, 1.0, 0.0);
            const double dt = 1.0e-5;
            time.set_dt(dt);

            Geometry2D      geo;
            Domain2DUniform D0(16, 10, 0.8, 0.5, "D0"); // hx=0.05
            Domain2DUniform D1(16, 10, 0.4, 0.5, "D1"); // hx=0.025
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), phi("phi"), mu("mu"), txx("txx"), tyy("tyy"), txy("txy");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            phi.set_geometry(geo);
            mu.set_geometry(geo);
            txx.set_geometry(geo);
            tyy.set_geometry(geo);
            txy.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1, phi0, phi1, mu0, mu1, txx0, txx1, tyy0, tyy1, txy0, txy1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            phi.set_center_field(&D0, phi0);
            phi.set_center_field(&D1, phi1);
            mu.set_corner_field(&D0, mu0);
            mu.set_corner_field(&D1, mu1);
            txx.set_center_field(&D0, txx0);
            txx.set_center_field(&D1, txx1);
            tyy.set_center_field(&D0, tyy0);
            tyy.set_center_field(&D1, tyy1);
            txy.set_corner_field(&D0, txy0);
            txy.set_corner_field(&D1, txy1);

            const double a_coef = 1.0;
            const double b_coef = 2.0;
            auto         fu     = [&](double x, double) { return a_coef + b_coef * x; };
            auto         fv     = [](double, double) { return 0.0; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                    set_neumann_val_2d(phi, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.init_nonnewton(&mu, &txx, &tyy, &txy, &phi);

            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();

            // Check Bz == 0 linear jz interpolation via MHDModule2D::computeLorentzAcceleration directly
            MHDModule2D mhd(&u, &v);
            mhd.init(&phi);
            mhd.solveElectricPotential();
            mhd.updateCurrentDensity();
            field2 fx0(D0.get_nx(), D0.get_ny()), fx1(D1.get_nx(), D1.get_ny());
            field2 fy0(D0.get_nx(), D0.get_ny()), fy1(D1.get_nx(), D1.get_ny());
            std::unordered_map<Domain2DUniform*, field2*> fx_map = {{&D0, &fx0}, {&D1, &fx1}};
            std::unordered_map<Domain2DUniform*, field2*> fy_map = {{&D0, &fy0}, {&D1, &fy1}};
            mhd.computeLorentzAcceleration(fx_map, fy_map);
            const double x_s      = 0.8;
            const double u_s      = a_coef + b_coef * x_s;
            const double mhd_coef = (phy.Ha * phy.Ha) / phy.Re;
            double       max_fx_err = 0.0;
            for (int j = 2; j < 8; ++j)
                max_fx_err = std::max(max_fx_err, std::abs(fx1(0, j) - (-mhd_coef * u_s)));
            check_le("S1c-MHD: Bz=0 unequal X-seam jz linear interp exact", max_fx_err, 1.0e-12);

            // Check FE predictor conv_x + applyLorentzForce across unequal X-seam
            ns.viscosity_update();
            ns.mu_shared_boundary_field_update();
            ns.stress_update();
            ns.tau_xy_shared_boundary_field_update();
            ns.stress_buffer_update();
            ns.euler_conv_diff_inner_nonnewton();
            ns.euler_conv_diff_outer_nonnewton();

            const double hx_L             = D0.get_hx();
            const double hx_R             = D1.get_hx();
            const double u_e              = u_s + 0.5 * b_coef * hx_R;
            const double u_w              = u_s - 0.5 * b_coef * hx_L;
            const double conv_exp         = (u_e * u_e - u_w * u_w) / (0.5 * (hx_L + hx_R));
            const double u_after_conv_exp = u_s - dt * conv_exp;
            double       max_fe_conv_err  = 0.0;
            for (int j = 2; j < 8; ++j)
                max_fe_conv_err = std::max(max_fe_conv_err, std::abs((u1(0, j) - u_after_conv_exp) / dt));
            check_le("S1c-FE: unequal X-seam normal convection exact", max_fe_conv_err, 1.0e-10);

            // Check AB3_AB2 + IPC step 1 matches FE + Lorentz on divergence-free linear u(x)=1+2x, v(y)=-2y
            {
                auto fu_df = [&](double x, double) { return a_coef + b_coef * x; };
                auto fv_df = [&](double, double y) { return -b_coef * y; };
                for (auto* d : geo.domains)
                {
                    for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                    {
                        if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                            continue;
                        set_dirichlet_func_2d(u, d, loc, fu_df);
                        set_dirichlet_func_2d(v, d, loc, fv_df);
                    }
                }
                populate_uv_2d(&D0, u0, v0, fu_df, fv_df);
                populate_uv_2d(&D1, u1, v1, fu_df, fv_df);
                p0.clear(0.0);
                p1.clear(0.0);

                ConcatPoissonSolver2D p_solver_ab(&p);
                ConcatNSSolver2D      ns_ab(&u, &v, &p, &p_solver_ab);
                ns_ab.set_time_scheme(TimeScheme2D::AB3_AB2);
                ns_ab.set_incremental_pressure(true);
                ns_ab.init_nonnewton(&mu, &txx, &tyy, &txy, &phi);
                ns_ab.phys_boundary_update();
                ns_ab.nondiag_shared_boundary_update();
                ns_ab.diag_shared_boundary_update();

                // Run 1 step; on a 1D x-only MHD force Fx(x) = -mhd_coef*(a+b*x), curl(Fx, 0) == 0,
                // so div(u*) == -dt * (b^2 + mhd_coef * b) is absorbed by 1D pressure p(x).
                // Compare AB3_AB2 step 1 against FE step 1 (with non-incremental projection):
                // both should give near-identical velocity at the seam (differing only by O(dt^2)).
                ns_ab.solve_nonnewton();
                const field2 u1_ab = u1;

                populate_uv_2d(&D0, u0, v0, fu_df, fv_df);
                populate_uv_2d(&D1, u1, v1, fu_df, fv_df);
                p0.clear(0.0);
                p1.clear(0.0);
                ConcatPoissonSolver2D p_solver_fe(&p);
                ConcatNSSolver2D      ns_fe(&u, &v, &p, &p_solver_fe);
                ns_fe.set_time_scheme(TimeScheme2D::FE);
                ns_fe.set_incremental_pressure(false);
                ns_fe.init_nonnewton(&mu, &txx, &tyy, &txy, &phi);
                ns_fe.phys_boundary_update();
                ns_fe.nondiag_shared_boundary_update();
                ns_fe.diag_shared_boundary_update();
                ns_fe.solve_nonnewton();

                double max_ab_fe_diff = 0.0;
                for (int j = 2; j < 8; ++j)
                    max_ab_fe_diff = std::max(max_ab_fe_diff, std::abs(u1_ab(0, j) - u1(0, j)));
                check_le("S1c-AB3vsFE: unequal X-seam Bz=0 step1 consistency", max_ab_fe_diff, 1.0e-7);
            }
        }

        // 1d: Pure quadratic u = eps * x^2 (Ha = 0) to isolate tau_xx divergence across unequal X-seam
        {
            phy.set_model_type(2);
            phy.set_carreau(0.25, 0.25, 2.0, 1.0, 1.0);
            phy.use_dimensionless_viscosity = false;
            phy.gamma_ref                   = 1.0;
            phy.set_enable_mhd(false);
            phy.set_Ha(0.0);
            phy.set_magnetic_field(0.0, 0.0, 0.0);
            const double dt = 1.0e-5;
            time.set_dt(dt);

            Geometry2D      geo;
            Domain2DUniform D0(16, 10, 0.8, 0.5, "D0"); // hx=0.05
            Domain2DUniform D1(16, 10, 0.4, 0.5, "D1"); // hx=0.025
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), mu("mu"), txx("txx"), tyy("tyy"), txy("txy");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            mu.set_geometry(geo);
            txx.set_geometry(geo);
            tyy.set_geometry(geo);
            txy.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1, mu0, mu1, txx0, txx1, tyy0, tyy1, txy0, txy1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            mu.set_corner_field(&D0, mu0);
            mu.set_corner_field(&D1, mu1);
            txx.set_center_field(&D0, txx0);
            txx.set_center_field(&D1, txx1);
            tyy.set_center_field(&D0, tyy0);
            tyy.set_center_field(&D1, tyy1);
            txy.set_corner_field(&D0, txy0);
            txy.set_corner_field(&D1, txy1);

            const double eps = 1.0e-5;
            auto         fu  = [&](double x, double) { return eps * x * x; };
            auto         fv  = [](double, double) { return 0.0; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.init_nonnewton(&mu, &txx, &tyy, &txy, nullptr);

            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();
            ns.viscosity_update();
            ns.mu_shared_boundary_field_update();
            ns.stress_update();
            ns.tau_xy_shared_boundary_field_update();
            ns.stress_buffer_update();

            const double u_seam_before = u1(0, 5);
            ns.euler_conv_diff_inner_nonnewton();
            ns.euler_conv_diff_outer_nonnewton();
            // tau_xx = 2 * mu * du/dx = 2 * 0.25 * (2*eps*x) = eps*x -> d(tau_xx)/dx = eps
            // Convection is O(eps^2) = O(1e-10)
            const double rate_obs = (u1(0, 5) - u_seam_before) / dt;
            const double rel_err  = std::abs(rate_obs - eps) / eps;
            check_le("S1d: unequal X-seam d(tau_xx)/dx exact on quadratic u", rel_err, 1.0e-4);
        }
    }

    // =========================================================================
    // Suite 2: 2D Newtonian NS (raw_vorticity_update + seam diff/conv FE & AB3)
    // =========================================================================
    void test_suite2_newtonian_2d()
    {
        std::cout << "\n=== Suite 2: 2D Newtonian NS Unequal-Step Seam ===\n";

        auto& phy  = PhysicsConfig::Get();
        auto& time = TimeAdvancingConfig::Get();
        phy.set_model_type(0);
        phy.set_nu(0.15);
        phy.set_enable_mhd(false);
        const double dt = 1.0e-4;
        time.set_dt(dt);

        // 2a: raw_vorticity_update on unequal X-seam and Y-seam
        {
            Geometry2D      geo;
            Domain2DUniform D0(10, 10, 1.0, 1.0, "D0"); // hx=0.1, hy=0.1
            Domain2DUniform D1(10, 10, 0.5, 1.0, "D1"); // hx=0.05, hy=0.1 (right of D0)
            Domain2DUniform D2(10, 10, 1.0, 0.5, "D2"); // hx=0.1, hy=0.05 (above D0)
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.connect(&D0, LocationType::YPositive, &D2);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), w("w");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            w.set_geometry(geo);

            field2 u0, u1, u2, v0, v1, v2, p0, p1, p2, w0, w1, w2;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            u.set_x_edge_field(&D2, u2);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            v.set_y_edge_field(&D2, v2);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            p.set_center_field(&D2, p2);
            w.set_center_field(&D0, w0);
            w.set_center_field(&D1, w1);
            w.set_center_field(&D2, w2);

            auto fu = [](double x, double y) { return 1.2 + 0.7 * x - 1.5 * y; };
            auto fv = [](double x, double y) { return -0.8 + 2.3 * x + 0.4 * y; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);
            populate_uv_2d(&D2, u2, v2, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.raw_vorticity_update(w);

            const double omega_exact = 2.3 - (-1.5);
            double       max_err     = 0.0;
            for (int j = 1; j < 10; ++j)
                max_err = std::max(max_err, std::abs(w1(0, j) - omega_exact));
            for (int i = 1; i < 10; ++i)
                max_err = std::max(max_err, std::abs(w2(i, 0) - omega_exact));
            check_le("S2a: raw_vorticity_update exact across unequal X/Y seams", max_err, 1.0e-12);
        }

        // 2b: Steady linear Couette shear across Y-seam + tangential advection (FE & AB3_AB2)
        for (int mode = 0; mode < 2; ++mode)
        {
            const bool is_multistep = (mode == 1);
            Geometry2D geo;
            Domain2DUniform D0(10, 12, 0.5, 0.6, "D0"); // hy=0.05
            Domain2DUniform D1(10, 12, 0.5, 0.3, "D1"); // hy=0.025
            geo.connect(&D0, LocationType::YPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);

            // u(y) = 1.0 + 2.0*y, v = 1.3 -> diffusion = 0, conv = -v*du/dy = -2.6
            auto fu = [](double, double y) { return 1.0 + 2.0 * y; };
            auto fv = [](double, double) { return 1.3; };

            for (auto* d : geo.domains)
            {
                u.set_boundary_type(d, LocationType::XNegative, PDEBoundaryType::Periodic);
                u.set_boundary_type(d, LocationType::XPositive, PDEBoundaryType::Periodic);
                v.set_boundary_type(d, LocationType::XNegative, PDEBoundaryType::Periodic);
                v.set_boundary_type(d, LocationType::XPositive, PDEBoundaryType::Periodic);
                p.set_boundary_type(d, LocationType::XNegative, PDEBoundaryType::Periodic);
                p.set_boundary_type(d, LocationType::XPositive, PDEBoundaryType::Periodic);
                for (auto loc : {LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.set_time_scheme(is_multistep ? TimeScheme2D::AB3_AB2 : TimeScheme2D::FE);
            ns.set_incremental_pressure(false);

            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();

            field2 u0_init = u0;
            field2 u1_init = u1;

            // With Periodic X, u*(y) = u(y) - 2.6*dt, v* = 1.3 is identically divergence-free,
            // so ns.solve() exercises both FE and AB3_AB2 multistep predictors with zero pressure perturbation.
            ns.solve();

            double max_err = 0.0;
            for (int i = 0; i < 10; ++i)
            {
                max_err = std::max(max_err, std::abs((u0(i, 11) - u0_init(i, 11)) / dt - (-2.6)));
                max_err = std::max(max_err, std::abs((u1(i, 0) - u1_init(i, 0)) / dt - (-2.6)));
            }
            check_le(is_multistep ? "S2b-AB3: 2D Newtonian Y-seam shear diff+conv exact" :
                                    "S2b-FE: 2D Newtonian Y-seam shear diff+conv exact",
                     max_err,
                     1.0e-11);
        }

        // 2c: Quadratic normal diffusion across X-seam (u = eps * x^2, v = 0)
        {
            Geometry2D      geo;
            Domain2DUniform D0(12, 8, 0.6, 0.4, "D0"); // hx=0.05
            Domain2DUniform D1(12, 8, 0.3, 0.4, "D1"); // hx=0.025
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);

            const double eps = 1.0e-5;
            auto         fu  = [&](double x, double) { return eps * x * x; };
            auto         fv  = [](double, double) { return 0.0; };
            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();

            const double u_before = u1(0, 4);
            ns.euler_conv_diff_inner();
            ns.euler_conv_diff_outer();

            const double expected = 2.0 * phy.nu * eps;
            const double rel_err  = std::abs((u1(0, 4) - u_before) / dt - expected) / expected;
            check_le("S2c: 2D Newtonian X-seam normal diffusion exact on quadratic u", rel_err, 1.0e-4);
        }
    }

    // =========================================================================
    // Suite 3: 3D Newtonian NS Unequal-Step Seams (X, Y, Z)
    // =========================================================================
    void test_suite3_newtonian_3d()
    {
        std::cout << "\n=== Suite 3: 3D Newtonian NS Unequal-Step Seams ===\n";

        auto& phy  = PhysicsConfig::Get();
        auto& time = TimeAdvancingConfig::Get();
        phy.set_model_type(0);
        phy.set_nu(0.12);
        const double dt = 1.0e-4;
        time.set_dt(dt);

        // Z-seam: D0 (hz = 0.1) below D1 (hz = 0.05)
        {
            Geometry3D      geo;
            Domain3DUniform D0(6, 6, 8, 0.6, 0.6, 0.8, "D0"); // hz = 0.1
            Domain3DUniform D1(6, 6, 8, 0.6, 0.6, 0.4, "D1"); // hz = 0.05
            geo.connect(&D0, LocationType::ZPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.axis(&D0, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);

            field3 u0, u1, v0, v1, w0, w1, p0, p1;
            u.set_x_face_center_field(&D0, u0);
            u.set_x_face_center_field(&D1, u1);
            v.set_y_face_center_field(&D0, v0);
            v.set_y_face_center_field(&D1, v1);
            w.set_z_face_center_field(&D0, w0);
            w.set_z_face_center_field(&D1, w1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);

            // u(z) = 1.0 + 2.5*z, v(z) = -0.5 + 1.5*z, w = 1.2 -> diff = 0, du/dt = -3.0, dv/dt = -1.8
            auto fu = [](double, double, double z) { return 1.0 + 2.5 * z; };
            auto fv = [](double, double, double z) { return -0.5 + 1.5 * z; };
            auto fw = [](double, double, double) { return 1.2; };

            const LocationType locs[6] = {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative,
                                          LocationType::YPositive, LocationType::ZNegative, LocationType::ZPositive};
            for (auto* d : geo.domains)
            {
                for (auto loc : locs)
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_3d(u, d, loc, fu);
                    set_dirichlet_func_3d(v, d, loc, fv);
                    set_dirichlet_func_3d(w, d, loc, fw);
                    p.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
                }
            }
            populate_uvw_3d(&D0, u0, v0, w0, fu, fv, fw);
            populate_uvw_3d(&D1, u1, v1, w1, fu, fv, fw);

            ConcatPoissonSolver3D p_solver(&p);
            ConcatNSSolver3D      ns(&u, &v, &w, &p, &p_solver);
            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();

            ns.euler_conv_diff_inner();
            ns.euler_conv_diff_outer();

            const double z0_7 = D0.get_offset_z() + 7.5 * D0.get_hz();
            const double z1_0 = D1.get_offset_z() + 0.5 * D1.get_hz();
            double       max_err = 0.0;
            for (int i = 2; i < 4; ++i)
            {
                for (int j = 2; j < 4; ++j)
                {
                    max_err = std::max(max_err, std::abs((u0(i, j, 7) - fu(0.0, 0.0, z0_7)) / dt - (-3.0)));
                    max_err = std::max(max_err, std::abs((u1(i, j, 0) - fu(0.0, 0.0, z1_0)) / dt - (-3.0)));
                    max_err = std::max(max_err, std::abs((v0(i, j, 7) - fv(0.0, 0.0, z0_7)) / dt - (-1.8)));
                    max_err = std::max(max_err, std::abs((v1(i, j, 0) - fv(0.0, 0.0, z1_0)) / dt - (-1.8)));
                }
            }
            check_le("S3a: 3D Newtonian Z-seam tangential diff+conv exact", max_err, 1.0e-11);
        }

        // 3D normal quadratic diffusion on Z-seam: w = eps * z^2
        {
            Geometry3D      geo;
            Domain3DUniform D0(6, 6, 8, 0.6, 0.6, 0.8, "D0");
            Domain3DUniform D1(6, 6, 8, 0.6, 0.6, 0.4, "D1");
            geo.connect(&D0, LocationType::ZPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.axis(&D0, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);

            field3 u0, u1, v0, v1, w0, w1, p0, p1;
            u.set_x_face_center_field(&D0, u0);
            u.set_x_face_center_field(&D1, u1);
            v.set_y_face_center_field(&D0, v0);
            v.set_y_face_center_field(&D1, v1);
            w.set_z_face_center_field(&D0, w0);
            w.set_z_face_center_field(&D1, w1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);

            const double eps = 1.0e-5;
            auto         fz  = [](double, double, double) { return 0.0; };
            auto         fw  = [&](double, double, double z) { return eps * z * z; };

            const LocationType locs[6] = {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative,
                                          LocationType::YPositive, LocationType::ZNegative, LocationType::ZPositive};
            for (auto* d : geo.domains)
            {
                for (auto loc : locs)
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_3d(u, d, loc, fz);
                    set_dirichlet_func_3d(v, d, loc, fz);
                    set_dirichlet_func_3d(w, d, loc, fw);
                    p.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
                }
            }
            populate_uvw_3d(&D0, u0, v0, w0, fz, fz, fw);
            populate_uvw_3d(&D1, u1, v1, w1, fz, fz, fw);

            ConcatPoissonSolver3D p_solver(&p);
            ConcatNSSolver3D      ns(&u, &v, &w, &p, &p_solver);
            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();

            const double w_before = w1(3, 3, 0);
            ns.euler_conv_diff_inner();
            ns.euler_conv_diff_outer();
            const double expected = 2.0 * phy.nu * eps;
            const double rel_err  = std::abs((w1(3, 3, 0) - w_before) / dt - expected) / expected;
            check_le("S3b: 3D Newtonian Z-seam normal diffusion exact on quadratic w", rel_err, 1.0e-4);
        }
    }

    // =========================================================================
    // Suite 4: 2D & 3D Scalar Solver Unequal-Step Seam Diffusion & CD2 Advection
    // =========================================================================
    void test_suite4_scalar_2d_3d()
    {
        std::cout << "\n=== Suite 4: 2D & 3D Scalar Unequal-Step Seam ===\n";

        auto&        time = TimeAdvancingConfig::Get();
        const double dt   = 1.0e-4;
        time.set_dt(dt);

        // 4a: 2D scalar across X-seam (hx_L=0.1, hx_R=0.05) for CD2, UW1, TVD(width2)
        const DifferenceSchemeType schemes[3] = {DifferenceSchemeType::Conv_Center2nd_Diff_Center2nd,
                                                 DifferenceSchemeType::Conv_Upwind1st_Diff_Center2nd,
                                                 DifferenceSchemeType::Conv_TVD_VanLeer_Diff_Center2nd};
        const char*                names[3]   = {"CD2", "UW1", "TVD"};

        for (int s_idx = 0; s_idx < 3; ++s_idx)
        {
            Geometry2D      geo;
            Domain2DUniform D0(10, 8, 1.0, 0.8, "D0"); // hx=0.1
            Domain2DUniform D1(10, 8, 0.5, 0.8, "D1"); // hx=0.05
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), s("s");
            u.set_geometry(geo);
            v.set_geometry(geo);
            s.set_geometry(geo);

            field2 u0, u1, v0, v1, s0, s1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            s.set_center_field(&D0, s0);
            s.set_center_field(&D1, s1);

            const double u_vel = (s_idx == 0) ? 1.3 : 0.0; // test CD2 conv+diff together, UW1/TVD pure diff
            const double slope = 2.5;
            auto         fs    = [&](double x, double) { return 1.0 + slope * x; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_val_2d(u, d, loc, u_vel);
                    set_dirichlet_val_2d(v, d, loc, 0.0);
                    if (loc == LocationType::XNegative || loc == LocationType::XPositive)
                        set_dirichlet_func_2d(s, d, loc, fs);
                    else
                        set_neumann_val_2d(s, d, loc, 0.0);
                }
            }
            u0.clear(u_vel);
            u1.clear(u_vel);
            v0.clear(0.0);
            v1.clear(0.0);
            for (auto* d : geo.domains)
            {
                field2& sf = *s.field_map[d];
                for (int i = 0; i < d->get_nx(); ++i)
                    for (int j = 0; j < d->get_ny(); ++j)
                        sf(i, j) = fs(d->get_offset_x() + (i + 0.5) * d->get_hx(),
                                      d->get_offset_y() + (j + 0.5) * d->get_hy());
            }
            u.buffer_map[&D0][LocationType::XPositive][0] = u_vel;
            for (int j = 0; j < 8; ++j)
            {
                u.buffer_map[&D0][LocationType::XPositive][j] = u_vel;
                u.buffer_map[&D1][LocationType::XPositive][j] = u_vel;
            }

            ScalarSolver2D solver(&u, &v, &s, 0.2, schemes[s_idx]);
            field2         s0_init = s0;
            field2         s1_init = s1;
            solver.solve();

            const double expected_rate = -u_vel * slope;
            double       max_err       = 0.0;
            for (int j = 2; j < 6; ++j)
            {
                max_err = std::max(max_err, std::abs((s0(9, j) - s0_init(9, j)) / dt - expected_rate));
                max_err = std::max(max_err, std::abs((s1(0, j) - s1_init(0, j)) / dt - expected_rate));
            }
            check_le(std::string("S4a-2D-") + names[s_idx] + ": linear scalar exact on unequal X-seam", max_err, 1.0e-11);
        }

        // 4b: 3D scalar across Z-seam (hz_D=0.1, hz_U=0.05) for CD2 and TVD(width2)
        for (int s_idx : {0, 2})
        {
            Geometry3D      geo;
            Domain3DUniform D0(6, 6, 8, 0.6, 0.6, 0.8, "D0");
            Domain3DUniform D1(6, 6, 8, 0.6, 0.6, 0.4, "D1");
            geo.connect(&D0, LocationType::ZPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.axis(&D0, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            Variable3D u("u"), v("v"), w("w"), s("s");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            s.set_geometry(geo);

            field3 u0, u1, v0, v1, w0, w1, s0, s1;
            u.set_x_face_center_field(&D0, u0);
            u.set_x_face_center_field(&D1, u1);
            v.set_y_face_center_field(&D0, v0);
            v.set_y_face_center_field(&D1, v1);
            w.set_z_face_center_field(&D0, w0);
            w.set_z_face_center_field(&D1, w1);
            s.set_center_field(&D0, s0);
            s.set_center_field(&D1, s1);

            const double w_vel = (s_idx == 0) ? 1.1 : 0.0;
            const double slope = 2.0;
            auto         fs    = [&](double, double, double z) { return 0.5 + slope * z; };

            const LocationType locs[6] = {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative,
                                          LocationType::YPositive, LocationType::ZNegative, LocationType::ZPositive};
            for (auto* d : geo.domains)
            {
                for (auto loc : locs)
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_val_3d(u, d, loc, 0.0);
                    set_dirichlet_val_3d(v, d, loc, 0.0);
                    set_dirichlet_val_3d(w, d, loc, w_vel);
                    if (loc == LocationType::ZNegative || loc == LocationType::ZPositive)
                        set_dirichlet_func_3d(s, d, loc, fs);
                    else
                        s.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
                }
            }
            u0.clear(0.0);
            u1.clear(0.0);
            v0.clear(0.0);
            v1.clear(0.0);
            w0.clear(w_vel);
            w1.clear(w_vel);
            w.buffer_map[&D0][LocationType::ZPositive]->clear(w_vel);
            w.buffer_map[&D1][LocationType::ZPositive]->clear(w_vel);
            for (auto* d : geo.domains)
            {
                field3& sf = *s.field_map[d];
                for (int i = 0; i < d->get_nx(); ++i)
                    for (int j = 0; j < d->get_ny(); ++j)
                        for (int k = 0; k < d->get_nz(); ++k)
                            sf(i, j, k) = fs(0.0, 0.0, d->get_offset_z() + (k + 0.5) * d->get_hz());
            }

            ScalarSolver3D solver(&u, &v, &w, &s, 0.2, schemes[s_idx]);
            solver.solve();

            const double z0_7          = D0.get_offset_z() + 7.5 * D0.get_hz();
            const double z1_0          = D1.get_offset_z() + 0.5 * D1.get_hz();
            const double expected_rate = -w_vel * slope;
            double       max_err       = 0.0;
            for (int i = 2; i < 4; ++i)
            {
                for (int j = 2; j < 4; ++j)
                {
                    max_err = std::max(max_err, std::abs((s0(i, j, 7) - fs(0.0, 0.0, z0_7)) / dt - expected_rate));
                    max_err = std::max(max_err, std::abs((s1(i, j, 0) - fs(0.0, 0.0, z1_0)) / dt - expected_rate));
                }
            }
            check_le(std::string("S4b-3D-") + names[s_idx] + ": linear scalar exact on unequal Z-seam", max_err, 1.0e-11);
        }
    }

    // =========================================================================
    // Suite 5: 2D MHD Bz != 0 (No hx*hy bug, div(J)=0 on equal & unequal seams)
    // =========================================================================
    void test_suite5_mhd_bz_nonzero()
    {
        std::cout << "\n=== Suite 5: 2D MHD Bz != 0 Conservation & Convergence ===\n";

        constexpr double PI   = 3.14159265358979323846;
        auto&            phy  = PhysicsConfig::Get();
        auto&            time = TimeAdvancingConfig::Get();
        phy.set_model_type(0);
        phy.set_nu(0.01);
        phy.set_Re(100.0);
        phy.set_enable_mhd(true);
        phy.set_Ha(10.0);
        phy.set_magnetic_field(0.0, 0.0, 1.0);
        time.set_dt(1.0e-3);

        // 5a: Analytical 1D solution u = 0, v = sin(pi*x) on [0,1]^2 -> phi = -cos(pi*x)/pi
        // Proves #L215 extra *hx*hy bug is gone and 2nd-order convergence holds.
        auto run_analytical_phi = [&](int N) -> double {
            Geometry2D      geo;
            Domain2DUniform D0(N, N, 1.0, 1.0, "D0");
            geo.add_domain(&D0);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), phi("phi");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            phi.set_geometry(geo);

            field2 u0, v0, p0, phi0;
            u.set_x_edge_field(&D0, u0);
            v.set_y_edge_field(&D0, v0);
            p.set_center_field(&D0, p0);
            phi.set_center_field(&D0, phi0);

            auto fu = [](double, double) { return 0.0; };
            auto fv = [&](double x, double) { return std::sin(PI * x); };
            for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
            {
                set_dirichlet_func_2d(u, &D0, loc, fu);
                set_dirichlet_func_2d(v, &D0, loc, fv);
                set_neumann_val_2d(p, &D0, loc, 0.0);
                set_neumann_val_2d(phi, &D0, loc, 0.0);
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.phys_boundary_update();

            MHDModule2D mhd(&u, &v);
            mhd.init(&phi);
            mhd.solveElectricPotential();
            mhd.updateCurrentDensity();

            double mean_diff = 0.0;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                {
                    const double xc = (i + 0.5) / N;
                    mean_diff += phi0(i, j) - (-std::cos(PI * xc) / PI);
                }
            mean_diff /= static_cast<double>(N * N);

            double max_err = 0.0;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                {
                    const double xc = (i + 0.5) / N;
                    max_err = std::max(max_err, std::abs((phi0(i, j) - mean_diff) - (-std::cos(PI * xc) / PI)));
                }
            return max_err;
        };

        const double err16 = run_analytical_phi(16);
        const double err32 = run_analytical_phi(32);
        const double ratio = err16 / err32;
        check_le("S5a: Bz=1 analytical phi error at N=32", err32, 5.0e-4);
        check_le("S5a: Bz=1 2nd-order convergence |ratio - 4|", std::abs(ratio - 4.0), 0.2);

        // 5b: Unequal-step 2-domain X-seam (hx_L=1/16, hx_R=1/32), smooth 2D velocity, check div(J) == 0 everywhere!
        {
            Geometry2D      geo;
            Domain2DUniform D0(8, 16, 0.5, 1.0, "D0");  // hx = 1/16
            Domain2DUniform D1(16, 16, 0.5, 1.0, "D1"); // hx = 1/32
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p"), phi("phi");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);
            phi.set_geometry(geo);

            field2 u0, u1, v0, v1, p0, p1, phi0, phi1;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            phi.set_center_field(&D0, phi0);
            phi.set_center_field(&D1, phi1);

            auto fu = [&](double x, double y) { return -std::sin(PI * x) * std::cos(PI * y); };
            auto fv = [&](double x, double y) { return std::cos(PI * x) * std::sin(PI * y); };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                    set_neumann_val_2d(phi, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
            ns.phys_boundary_update();
            ns.nondiag_shared_boundary_update();
            ns.diag_shared_boundary_update();

            MHDModule2D mhd(&u, &v);
            mhd.init(&phi);
            mhd.solveElectricPotential();
            mhd.updateCurrentDensity();

            // Independently reconstruct discrete Jx, Jy from phi and u, v and check max |div_h(J)|
            const double hx0     = D0.get_hx();
            const double hx1     = D1.get_hx();
            const double hy      = D0.get_hy();
            const double hx_seam = 0.5 * (hx0 + hx1);

            auto eval_v_c = [&](Domain2DUniform* d, int i, int j) {
                const field2& vf = *v.field_map[d];
                const double  vt = (j + 1 < d->get_ny()) ? vf(i, j + 1) : v.buffer_map[d][LocationType::YPositive][i];
                return 0.5 * (vf(i, j) + vt);
            };
            auto eval_u_c = [&](Domain2DUniform* d, int i, int j) {
                const field2& uf = *u.field_map[d];
                const double  ur = (i + 1 < d->get_nx()) ? uf(i + 1, j) : u.buffer_map[d][LocationType::XPositive][j];
                return 0.5 * (uf(i, j) + ur);
            };

            double max_div_j     = 0.0;
            double max_div_j_int = 0.0;
            int    worst_dom = -1, worst_i = -1, worst_j = -1;
            for (int d_idx = 0; d_idx < static_cast<int>(geo.domains.size()); ++d_idx)
            {
                auto*         d    = geo.domains[d_idx];
                const int     nx   = d->get_nx();
                const int     ny   = d->get_ny();
                const double  hx   = d->get_hx();
                const field2& phif = *phi.field_map[d];
                for (int i = 0; i < nx; ++i)
                {
                    for (int j = 0; j < ny; ++j)
                    {
                        // West Jx
                        double jx_w = 0.0;
                        if (i > 0)
                        {
                            const double v_on_u = 0.5 * (eval_v_c(d, i - 1, j) + eval_v_c(d, i, j));
                            jx_w                = -(phif(i, j) - phif(i - 1, j)) / hx + v_on_u;
                        }
                        else if (d == &D1)
                        {
                            const double v_on_u =
                                (hx1 * eval_v_c(&D0, D0.get_nx() - 1, j) + hx0 * eval_v_c(&D1, 0, j)) / (hx0 + hx1);
                            jx_w = -(phi1(0, j) - phi0(D0.get_nx() - 1, j)) / hx_seam + v_on_u;
                        }
                        // else XNegative physical Neumann wall -> jx_w = 0

                        // East Jx
                        double jx_e = 0.0;
                        if (i + 1 < nx)
                        {
                            const double v_on_u = 0.5 * (eval_v_c(d, i, j) + eval_v_c(d, i + 1, j));
                            jx_e                = -(phif(i + 1, j) - phif(i, j)) / hx + v_on_u;
                        }
                        else if (d == &D0)
                        {
                            const double v_on_u =
                                (hx1 * eval_v_c(&D0, D0.get_nx() - 1, j) + hx0 * eval_v_c(&D1, 0, j)) / (hx0 + hx1);
                            jx_e = -(phi1(0, j) - phi0(D0.get_nx() - 1, j)) / hx_seam + v_on_u;
                        }

                        // South Jy
                        double jy_s = 0.0;
                        if (j > 0)
                        {
                            const double u_on_v = 0.5 * (eval_u_c(d, i, j - 1) + eval_u_c(d, i, j));
                            jy_s                = -(phif(i, j) - phif(i, j - 1)) / hy - u_on_v;
                        }

                        // North Jy
                        double jy_n = 0.0;
                        if (j + 1 < ny)
                        {
                            const double u_on_v = 0.5 * (eval_u_c(d, i, j) + eval_u_c(d, i, j + 1));
                            jy_n                = -(phif(i, j + 1) - phif(i, j)) / hy - u_on_v;
                        }

                        const double div_j = (jx_e - jx_w) / hx + (jy_n - jy_s) / hy;
                        if (std::abs(div_j) > max_div_j)
                        {
                            max_div_j = std::abs(div_j);
                            worst_dom = d_idx;
                            worst_i   = i;
                            worst_j   = j;
                        }
                        if (!((d == &D0 && i == nx - 1) || (d == &D1 && i == 0)))
                            max_div_j_int = std::max(max_div_j_int, std::abs(div_j));
                    }
                }
            }
            std::cout << "  [INFO] S5b max_div_j=" << std::scientific << max_div_j
                      << " at (dom=" << worst_dom << ", i=" << worst_i << ", j=" << worst_j
                      << "), non-seam max=" << max_div_j_int << std::defaultfloat << std::endl;
            // Default ConcatPoissonSolver2D GMRES tol is 1e-8 on the hx^2-scaled Schur system,
            // so max|div(J)| is bounded by O(tol / hx^2) (~1e-6); interior cells are ~1e-13.
            check_le("S5b: Bz=1 unequal X-seam discrete max|div(J)| (non-seam)", max_div_j_int, 1.0e-11);
            check_le("S5b: Bz=1 unequal X-seam discrete max|div(J)| (all incl. GMRES seam)", max_div_j, 5.0e-6);

            // Also confirm Lorentz acceleration is finite and well-behaved across seam
            field2 fx0(D0.get_nx(), D0.get_ny()), fx1(D1.get_nx(), D1.get_ny());
            field2 fy0(D0.get_nx(), D0.get_ny()), fy1(D1.get_nx(), D1.get_ny());
            std::unordered_map<Domain2DUniform*, field2*> fx_map = {{&D0, &fx0}, {&D1, &fx1}};
            std::unordered_map<Domain2DUniform*, field2*> fy_map = {{&D0, &fy0}, {&D1, &fy1}};
            mhd.computeLorentzAcceleration(fx_map, fy_map);
            double max_nonfinite = 0.0;
            for (auto* d : geo.domains)
                for (int i = 0; i < d->get_nx(); ++i)
                    for (int j = 0; j < d->get_ny(); ++j)
                        if (!std::isfinite((*fx_map[d])(i, j)) || !std::isfinite((*fy_map[d])(i, j)))
                            max_nonfinite += 1.0;
            check_le("S5b: Bz=1 unequal X-seam Lorentz acceleration finite", max_nonfinite, 0.0);
        }
    }

    // =========================================================================
    // Suite 6: 2D & 3D Physical PPE Cross-Velocity Gradients on Unequal Seams
    // =========================================================================
    void test_suite6_physical_pe_2d_3d()
    {
        std::cout << "\n=== Suite 6: 2D & 3D Physical PPE Unequal-Step Seams ===\n";

        // 6a: 2D X-seam (hx_L=0.1, hx_R=0.05) + Y-seam (hy_B=0.1, hy_T=0.05)
        {
            Geometry2D      geo;
            Domain2DUniform D0(8, 8, 0.8, 0.8, "D0"); // hx=0.1, hy=0.1
            Domain2DUniform D1(8, 8, 0.4, 0.8, "D1"); // hx=0.05, hy=0.1
            Domain2DUniform D2(8, 8, 0.8, 0.4, "D2"); // hx=0.1, hy=0.05
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.connect(&D0, LocationType::YPositive, &D2);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D u("u"), v("v"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            p.set_geometry(geo);

            field2 u0, u1, u2, v0, v1, v2, p0, p1, p2;
            u.set_x_edge_field(&D0, u0);
            u.set_x_edge_field(&D1, u1);
            u.set_x_edge_field(&D2, u2);
            v.set_y_edge_field(&D0, v0);
            v.set_y_edge_field(&D1, v1);
            v.set_y_edge_field(&D2, v2);
            p.set_center_field(&D0, p0);
            p.set_center_field(&D1, p1);
            p.set_center_field(&D2, p2);

            auto fu = [](double x, double y) { return 0.5 * x + 1.3 * y + 0.4 * y * y; };
            auto fv = [](double x, double y) { return 0.7 * x + 0.6 * x * x - 0.5 * y; };

            for (auto* d : geo.domains)
            {
                for (auto loc : {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_2d(u, d, loc, fu);
                    set_dirichlet_func_2d(v, d, loc, fv);
                    set_neumann_val_2d(p, d, loc, 0.0);
                }
            }
            populate_uv_2d(&D0, u0, v0, fu, fv);
            populate_uv_2d(&D1, u1, v1, fu, fv);
            populate_uv_2d(&D2, u2, v2, fu, fv);

            ConcatPoissonSolver2D p_solver(&p);
            PhysicalPESolver2D    ppe(&u, &v, &p, &p_solver, 1.0);
            ppe.phys_boundary_update();
            ppe.nondiag_shared_boundary_update();
            ppe.diag_shared_boundary_update();
            ppe.calc_rhs();

            double max_dvdx_err = 0.0;
            for (int j = 2; j < 6; ++j)
            {
                const double x_L = D0.get_offset_x() + (7 + 0.5) * D0.get_hx();
                const double x_R = D1.get_offset_x() + (0 + 0.5) * D1.get_hx();
                max_dvdx_err     = std::max(max_dvdx_err, std::abs((*ppe.dvdx_map[&D0])(7, j) - (0.7 + 1.2 * x_L)));
                max_dvdx_err     = std::max(max_dvdx_err, std::abs((*ppe.dvdx_map[&D1])(0, j) - (0.7 + 1.2 * x_R)));
            }
            double max_dudy_err = 0.0;
            for (int i = 2; i < 6; ++i)
            {
                const double y_B = D0.get_offset_y() + (7 + 0.5) * D0.get_hy();
                const double y_T = D2.get_offset_y() + (0 + 0.5) * D2.get_hy();
                max_dudy_err     = std::max(max_dudy_err, std::abs((*ppe.dudy_map[&D0])(i, 7) - (1.3 + 0.8 * y_B)));
                max_dudy_err     = std::max(max_dudy_err, std::abs((*ppe.dudy_map[&D2])(i, 0) - (1.3 + 0.8 * y_T)));
            }
            check_le("S6a: 2D PhysicalPE dvdx exact on unequal X-seam", max_dvdx_err, 1.0e-12);
            check_le("S6a: 2D PhysicalPE dudy exact on unequal Y-seam", max_dudy_err, 1.0e-12);
        }

        // 6b: 3D X-seam (hx_L=0.1, hx_R=0.05), Y-seam (hy_B=0.1, hy_T=0.05), Z-seam (hz_D=0.1, hz_U=0.05)
        {
            Geometry3D      geo;
            Domain3DUniform D0(6, 6, 6, 0.6, 0.6, 0.6, "D0");
            Domain3DUniform DX(6, 6, 6, 0.3, 0.6, 0.6, "DX");
            Domain3DUniform DY(6, 6, 6, 0.6, 0.3, 0.6, "DY");
            Domain3DUniform DZ(6, 6, 6, 0.6, 0.6, 0.3, "DZ");
            geo.connect(&D0, LocationType::XPositive, &DX);
            geo.connect(&D0, LocationType::YPositive, &DY);
            geo.connect(&D0, LocationType::ZPositive, &DZ);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.axis(&D0, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);

            field3 u0, ux, uy, uz, v0, vx, vy, vz, w0, wx, wy, wz, p0, px, py, pz;
            u.set_x_face_center_field(&D0, u0);
            u.set_x_face_center_field(&DX, ux);
            u.set_x_face_center_field(&DY, uy);
            u.set_x_face_center_field(&DZ, uz);
            v.set_y_face_center_field(&D0, v0);
            v.set_y_face_center_field(&DX, vx);
            v.set_y_face_center_field(&DY, vy);
            v.set_y_face_center_field(&DZ, vz);
            w.set_z_face_center_field(&D0, w0);
            w.set_z_face_center_field(&DX, wx);
            w.set_z_face_center_field(&DY, wy);
            w.set_z_face_center_field(&DZ, wz);
            p.set_center_field(&D0, p0);
            p.set_center_field(&DX, px);
            p.set_center_field(&DY, py);
            p.set_center_field(&DZ, pz);

            auto fu = [](double x, double y, double z) { return 0.3 * x + 1.1 * y + 0.5 * y * y - 0.8 * z + 0.4 * z * z; };
            auto fv = [](double x, double y, double z) { return 0.9 * x + 0.6 * x * x - 0.3 * y + 1.2 * z + 0.3 * z * z; };
            auto fw = [](double x, double y, double z) { return -0.7 * x + 0.4 * x * x + 0.8 * y + 0.5 * y * y + 0.2 * z; };

            const LocationType locs[6] = {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative,
                                          LocationType::YPositive, LocationType::ZNegative, LocationType::ZPositive};
            for (auto* d : geo.domains)
            {
                for (auto loc : locs)
                {
                    if (geo.adjacency.count(d) && geo.adjacency.at(d).count(loc))
                        continue;
                    set_dirichlet_func_3d(u, d, loc, fu);
                    set_dirichlet_func_3d(v, d, loc, fv);
                    set_dirichlet_func_3d(w, d, loc, fw);
                    p.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
                }
            }
            populate_uvw_3d(&D0, u0, v0, w0, fu, fv, fw);
            populate_uvw_3d(&DX, ux, vx, wx, fu, fv, fw);
            populate_uvw_3d(&DY, uy, vy, wy, fu, fv, fw);
            populate_uvw_3d(&DZ, uz, vz, wz, fu, fv, fw);

            ConcatPoissonSolver3D p_solver(&p);
            PhysicalPESolver3D    ppe(&u, &v, &w, &p, &p_solver, 1.0);
            ppe.phys_boundary_update();
            ppe.nondiag_shared_boundary_update();
            ppe.diag_shared_boundary_update();
            ppe.calc_rhs();

            double max_err = 0.0;
            for (int a = 2; a < 4; ++a)
            {
                for (int b = 2; b < 4; ++b)
                {
                    const double xL = D0.get_offset_x() + 5.5 * D0.get_hx();
                    const double xR = DX.get_offset_x() + 0.5 * DX.get_hx();
                    max_err         = std::max(max_err, std::abs((*ppe.dvdx_map[&D0])(5, a, b) - (0.9 + 1.2 * xL)));
                    max_err         = std::max(max_err, std::abs((*ppe.dvdx_map[&DX])(0, a, b) - (0.9 + 1.2 * xR)));
                    max_err         = std::max(max_err, std::abs((*ppe.dwdx_map[&D0])(5, a, b) - (-0.7 + 0.8 * xL)));
                    max_err         = std::max(max_err, std::abs((*ppe.dwdx_map[&DX])(0, a, b) - (-0.7 + 0.8 * xR)));

                    const double yB = D0.get_offset_y() + 5.5 * D0.get_hy();
                    const double yT = DY.get_offset_y() + 0.5 * DY.get_hy();
                    max_err         = std::max(max_err, std::abs((*ppe.dudy_map[&D0])(a, 5, b) - (1.1 + 1.0 * yB)));
                    max_err         = std::max(max_err, std::abs((*ppe.dudy_map[&DY])(a, 0, b) - (1.1 + 1.0 * yT)));
                    max_err         = std::max(max_err, std::abs((*ppe.dwdy_map[&D0])(a, 5, b) - (0.8 + 1.0 * yB)));
                    max_err         = std::max(max_err, std::abs((*ppe.dwdy_map[&DY])(a, 0, b) - (0.8 + 1.0 * yT)));

                    const double zD = D0.get_offset_z() + 5.5 * D0.get_hz();
                    const double zU = DZ.get_offset_z() + 0.5 * DZ.get_hz();
                    max_err         = std::max(max_err, std::abs((*ppe.dudz_map[&D0])(a, b, 5) - (-0.8 + 0.8 * zD)));
                    max_err         = std::max(max_err, std::abs((*ppe.dudz_map[&DZ])(a, b, 0) - (-0.8 + 0.8 * zU)));
                    max_err         = std::max(max_err, std::abs((*ppe.dvdz_map[&D0])(a, b, 5) - (1.2 + 0.6 * zD)));
                    max_err         = std::max(max_err, std::abs((*ppe.dvdz_map[&DZ])(a, b, 0) - (1.2 + 0.6 * zU)));
                }
            }
            check_le("S6b: 3D PhysicalPE all 6 cross-gradients exact on unequal X/Y/Z seams", max_err, 1.0e-12);
        }
    }

    // =========================================================================
    // Suite 7: io/stat.cpp Area/Volume-Weighted calc_rms
    // =========================================================================
    void test_suite7_calc_rms()
    {
        std::cout << "\n=== Suite 7: Area/Volume-Weighted calc_rms ===\n";

        // 2D unequal cell area (equal physical area 1.0 each, 2x finer on D1)
        {
            Geometry2D      geo;
            Domain2DUniform D0(10, 10, 1.0, 1.0, "D0");
            Domain2DUniform D1(20, 10, 1.0, 1.0, "D1");
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D s("s");
            s.set_geometry(geo);
            field2 s0, s1;
            s.set_center_field(&D0, s0);
            s.set_center_field(&D1, s1);
            s0.clear(1.0);
            s1.clear(3.0);

            const double rms_obs = calc_rms(s);
            const double rms_exp = std::sqrt(5.0);
            check_le("S7a: 2D calc_rms area-weighted on unequal-step domains", std::abs(rms_obs - rms_exp), 1.0e-14);
        }

        // 3D unequal cell volume (equal physical volume 1.0 each, 2x finer on D1)
        {
            Geometry3D      geo;
            Domain3DUniform D0(5, 5, 5, 1.0, 1.0, 1.0, "D0");
            Domain3DUniform D1(10, 5, 5, 1.0, 1.0, 1.0, "D1");
            geo.connect(&D0, LocationType::XPositive, &D1);
            geo.axis(&D0, LocationType::XNegative);
            geo.axis(&D0, LocationType::YNegative);
            geo.axis(&D0, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            Variable3D s("s");
            s.set_geometry(geo);
            field3 s0, s1;
            s.set_center_field(&D0, s0);
            s.set_center_field(&D1, s1);
            s0.clear(2.0);
            s1.clear(4.0);

            const double rms_obs = calc_rms(s);
            const double rms_exp = std::sqrt(10.0);
            check_le("S7b: 3D calc_rms volume-weighted on unequal-step domains", std::abs(rms_obs - rms_exp), 1.0e-14);
        }
    }
} // namespace

int main()
{
    test_suite1_nonnewton_2d();
    test_suite2_newtonian_2d();
    test_suite3_newtonian_3d();
    test_suite4_scalar_2d_3d();
    test_suite5_mhd_bz_nonzero();
    test_suite6_physical_pe_2d_3d();
    test_suite7_calc_rms();

    std::cout << "\n========================================\n";
    std::cout << "Total checks: " << g_total_checks << ", Failed: " << g_failed_checks << "\n";
    std::cout << "========================================\n";
    return (g_failed_checks == 0) ? 0 : 1;
}
