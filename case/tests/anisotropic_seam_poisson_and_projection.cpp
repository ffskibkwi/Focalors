#include "base/config.h"
#include "base/domain/domain2d.h"
#include "base/domain/geometry2d.h"
#include "base/domain/variable2d.h"
#include "base/field/field2.h"
#include "base/location_boundary.h"
#include "ns/boundary_2d_utils.h"
#include "ns/ns_solver2d.h"
#include "pe/concat/concat_solver2d.h"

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

    // Independent exact finite-volume discrete Laplacian for a multi-domain 2D Variable2D.
    // Uses physical ghost conventions of ConcatPoissonSolver2D::boundary_assembly() on physical
    // boundaries, and exact cell-center distance d_Gamma = 0.5 * (h_n,D + h_n,N) across Adjacented seams.
    std::unordered_map<Domain2DUniform*, field2>
    eval_fv_laplacian_2d(const Geometry2D&                                   geo,
                         const Variable2D&                                   p_var,
                         const std::unordered_map<Domain2DUniform*, field2>& p_fields)
    {
        std::unordered_map<Domain2DUniform*, field2> lap;
        for (auto* dom : geo.domains)
        {
            const int    nx = dom->get_nx();
            const int    ny = dom->get_ny();
            const double hx = dom->get_hx();
            const double hy = dom->get_hy();

            const field2& p = p_fields.at(dom);
            field2        out(nx, ny);

            const auto& types = p_var.boundary_type_map.at(dom);
            const auto& bufs  = p_var.buffer_map.at(dom);

            auto adj_dom = [&](LocationType loc) -> Domain2DUniform* {
                auto it = geo.adjacency.find(dom);
                if (it == geo.adjacency.end())
                    return nullptr;
                auto lit = it->second.find(loc);
                return (lit == it->second.end()) ? nullptr : lit->second;
            };

            const auto txneg = types.at(LocationType::XNegative);
            const auto txpos = types.at(LocationType::XPositive);
            const auto tyneg = types.at(LocationType::YNegative);
            const auto typos = types.at(LocationType::YPositive);

            Domain2DUniform* d_xneg = adj_dom(LocationType::XNegative);
            Domain2DUniform* d_xpos = adj_dom(LocationType::XPositive);
            Domain2DUniform* d_yneg = adj_dom(LocationType::YNegative);
            Domain2DUniform* d_ypos = adj_dom(LocationType::YPositive);

            const double* bxneg = bufs.count(LocationType::XNegative) ? bufs.at(LocationType::XNegative) : nullptr;
            const double* bxpos = bufs.count(LocationType::XPositive) ? bufs.at(LocationType::XPositive) : nullptr;
            const double* byneg = bufs.count(LocationType::YNegative) ? bufs.at(LocationType::YNegative) : nullptr;
            const double* bypos = bufs.count(LocationType::YPositive) ? bufs.at(LocationType::YPositive) : nullptr;

            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    const double pc = p(i, j);

                    // West face flux: (p_c - p_W) / d_W
                    double flux_w = 0.0;
                    if (i > 0)
                    {
                        flux_w = (pc - p(i - 1, j)) / hx;
                    }
                    else if (txneg == PDEBoundaryType::Adjacented)
                    {
                        const field2& pn = p_fields.at(d_xneg);
                        const double  dw = 0.5 * (hx + d_xneg->get_hx());
                        flux_w           = (pc - pn(d_xneg->get_nx() - 1, j)) / dw;
                    }
                    else if (txneg == PDEBoundaryType::Dirichlet)
                    {
                        flux_w = (pc - (bxneg ? bxneg[j] : 0.0)) / hx;
                    }
                    else if (txneg == PDEBoundaryType::Neumann)
                    {
                        flux_w = bxneg ? bxneg[j] : 0.0;
                    }
                    else if (txneg == PDEBoundaryType::Periodic)
                    {
                        flux_w = (pc - p(nx - 1, j)) / hx;
                    }

                    // East face flux: (p_E - p_c) / d_E
                    double flux_e = 0.0;
                    if (i + 1 < nx)
                    {
                        flux_e = (p(i + 1, j) - pc) / hx;
                    }
                    else if (txpos == PDEBoundaryType::Adjacented)
                    {
                        const field2& pn = p_fields.at(d_xpos);
                        const double  de = 0.5 * (hx + d_xpos->get_hx());
                        flux_e           = (pn(0, j) - pc) / de;
                    }
                    else if (txpos == PDEBoundaryType::Dirichlet)
                    {
                        flux_e = ((bxpos ? bxpos[j] : 0.0) - pc) / hx;
                    }
                    else if (txpos == PDEBoundaryType::Neumann)
                    {
                        flux_e = bxpos ? bxpos[j] : 0.0;
                    }
                    else if (txpos == PDEBoundaryType::Periodic)
                    {
                        flux_e = (p(0, j) - pc) / hx;
                    }

                    // South face flux: (p_c - p_S) / d_S
                    double flux_s = 0.0;
                    if (j > 0)
                    {
                        flux_s = (pc - p(i, j - 1)) / hy;
                    }
                    else if (tyneg == PDEBoundaryType::Adjacented)
                    {
                        const field2& pn = p_fields.at(d_yneg);
                        const double  ds = 0.5 * (hy + d_yneg->get_hy());
                        flux_s           = (pc - pn(i, d_yneg->get_ny() - 1)) / ds;
                    }
                    else if (tyneg == PDEBoundaryType::Dirichlet)
                    {
                        flux_s = (pc - (byneg ? byneg[i] : 0.0)) / hy;
                    }
                    else if (tyneg == PDEBoundaryType::Neumann)
                    {
                        flux_s = byneg ? byneg[i] : 0.0;
                    }
                    else if (tyneg == PDEBoundaryType::Periodic)
                    {
                        flux_s = (pc - p(i, ny - 1)) / hy;
                    }

                    // North face flux: (p_N - p_c) / d_N
                    double flux_n = 0.0;
                    if (j + 1 < ny)
                    {
                        flux_n = (p(i, j + 1) - pc) / hy;
                    }
                    else if (typos == PDEBoundaryType::Adjacented)
                    {
                        const field2& pn = p_fields.at(d_ypos);
                        const double  dn = 0.5 * (hy + d_ypos->get_hy());
                        flux_n           = (pn(i, 0) - pc) / dn;
                    }
                    else if (typos == PDEBoundaryType::Dirichlet)
                    {
                        flux_n = ((bypos ? bypos[i] : 0.0) - pc) / hy;
                    }
                    else if (typos == PDEBoundaryType::Neumann)
                    {
                        flux_n = bypos ? bypos[i] : 0.0;
                    }
                    else if (typos == PDEBoundaryType::Periodic)
                    {
                        flux_n = (p(i, 0) - pc) / hy;
                    }

                    out(i, j) = (flux_e - flux_w) / hx + (flux_n - flux_s) / hy;
                }
            }

            lap.emplace(dom, std::move(out));
        }
        return lap;
    }

    double max_diff_2d(const Geometry2D&                                   geo,
                       const std::unordered_map<Domain2DUniform*, field2*>& a,
                       const std::unordered_map<Domain2DUniform*, field2>&  b,
                       bool                                                 remove_area_mean = false)
    {
        double mean_a = 0.0;
        double mean_b = 0.0;
        if (remove_area_mean)
        {
            double area_sum = 0.0;
            for (auto* dom : geo.domains)
            {
                const double cell_area = dom->get_hx() * dom->get_hy();
                const field2& fa       = *a.at(dom);
                const field2& fb       = b.at(dom);
                for (int i = 0; i < dom->get_nx(); ++i)
                {
                    for (int j = 0; j < dom->get_ny(); ++j)
                    {
                        mean_a += fa(i, j) * cell_area;
                        mean_b += fb(i, j) * cell_area;
                    }
                }
                area_sum += static_cast<double>(dom->get_nx() * dom->get_ny()) * cell_area;
            }
            mean_a /= area_sum;
            mean_b /= area_sum;
        }

        double err = 0.0;
        for (auto* dom : geo.domains)
        {
            const field2& fa = *a.at(dom);
            const field2& fb = b.at(dom);
            for (int i = 0; i < dom->get_nx(); ++i)
            {
                for (int j = 0; j < dom->get_ny(); ++j)
                {
                    err = std::max(err, std::abs((fa(i, j) - mean_a) - (fb(i, j) - mean_b)));
                }
            }
        }
        return err;
    }

    double smooth_p(double x, double y)
    {
        return std::sin(1.7 * x + 0.35) * std::cos(2.3 * y - 0.2) + 0.25 * x * x - 0.15 * y * y + 0.4 * x * y;
    }

    void fill_exact_p(const Geometry2D& geo, std::unordered_map<Domain2DUniform*, field2>& exact_map)
    {
        for (auto* dom : geo.domains)
        {
            const int    nx = dom->get_nx();
            const int    ny = dom->get_ny();
            const double hx = dom->get_hx();
            const double hy = dom->get_hy();
            const double ox = dom->get_offset_x();
            const double oy = dom->get_offset_y();

            field2 f(nx, ny);
            for (int i = 0; i < nx; ++i)
            {
                const double x = ox + (i + 0.5) * hx;
                for (int j = 0; j < ny; ++j)
                {
                    const double y = oy + (j + 0.5) * hy;
                    f(i, j)        = smooth_p(x, y);
                }
            }
            exact_map.emplace(dom, std::move(f));
        }
    }

    // Populate non-zero physical Dirichlet/Neumann boundary buffers from smooth_p (or zero)
    // and set RHS = exact discrete FV Laplacian(p_exact) so exact solution is p_exact.
    void setup_discrete_exact_problem(const Geometry2D&                             geo,
                                      Variable2D&                                   p_var,
                                      std::unordered_map<Domain2DUniform*, field2>& exact_map,
                                      bool                                          nonzero_bc)
    {
        fill_exact_p(geo, exact_map);

        for (auto* dom : geo.domains)
        {
            const int    nx = dom->get_nx();
            const int    ny = dom->get_ny();
            const double hx = dom->get_hx();
            const double hy = dom->get_hy();
            const double ox = dom->get_offset_x();
            const double oy = dom->get_offset_y();

            auto& types = p_var.boundary_type_map.at(dom);
            auto& bufs  = p_var.buffer_map.at(dom);

            if (types[LocationType::XNegative] == PDEBoundaryType::Dirichlet)
            {
                for (int j = 0; j < ny; ++j)
                    bufs[LocationType::XNegative][j] =
                        nonzero_bc ? smooth_p(ox - 0.5 * hx, oy + (j + 0.5) * hy) : 0.0;
            }
            else if (types[LocationType::XNegative] == PDEBoundaryType::Neumann)
            {
                for (int j = 0; j < ny; ++j)
                    bufs[LocationType::XNegative][j] =
                        nonzero_bc ? 0.3 * std::cos(1.1 * (oy + (j + 0.5) * hy)) : 0.0;
            }

            if (types[LocationType::XPositive] == PDEBoundaryType::Dirichlet)
            {
                for (int j = 0; j < ny; ++j)
                    bufs[LocationType::XPositive][j] =
                        nonzero_bc ? smooth_p(ox + (nx + 0.5) * hx, oy + (j + 0.5) * hy) : 0.0;
            }
            else if (types[LocationType::XPositive] == PDEBoundaryType::Neumann)
            {
                for (int j = 0; j < ny; ++j)
                    bufs[LocationType::XPositive][j] =
                        nonzero_bc ? -0.25 * std::sin(1.4 * (oy + (j + 0.5) * hy)) : 0.0;
            }

            if (types[LocationType::YNegative] == PDEBoundaryType::Dirichlet)
            {
                for (int i = 0; i < nx; ++i)
                    bufs[LocationType::YNegative][i] =
                        nonzero_bc ? smooth_p(ox + (i + 0.5) * hx, oy - 0.5 * hy) : 0.0;
            }
            else if (types[LocationType::YNegative] == PDEBoundaryType::Neumann)
            {
                for (int i = 0; i < nx; ++i)
                    bufs[LocationType::YNegative][i] =
                        nonzero_bc ? 0.2 * std::sin(1.3 * (ox + (i + 0.5) * hx)) : 0.0;
            }

            if (types[LocationType::YPositive] == PDEBoundaryType::Dirichlet)
            {
                for (int i = 0; i < nx; ++i)
                    bufs[LocationType::YPositive][i] =
                        nonzero_bc ? smooth_p(ox + (i + 0.5) * hx, oy + (ny + 0.5) * hy) : 0.0;
            }
            else if (types[LocationType::YPositive] == PDEBoundaryType::Neumann)
            {
                for (int i = 0; i < nx; ++i)
                    bufs[LocationType::YPositive][i] =
                        nonzero_bc ? -0.18 * std::cos(1.6 * (ox + (i + 0.5) * hx)) : 0.0;
            }
        }

        auto rhs_map = eval_fv_laplacian_2d(geo, p_var, exact_map);
        for (auto* dom : geo.domains)
        {
            (*p_var.field_map.at(dom)) = rhs_map.at(dom);
        }
    }

    // -------------------------------------------------------------------------
    // Test 1: Single-domain anisotropic hx != hy (both nx > ny and nx < ny swap_xy)
    // -------------------------------------------------------------------------
    void test_1_single_domain_anisotropic()
    {
        std::cout << "\n=== Test 1: Single-domain anisotropic hx != hy (swap_xy=false/true) ===" << std::endl;

        struct CaseCfg
        {
            std::string name;
            int         nx, ny;
            double      lx, ly;
            bool        pure_neumann;
        };
        const std::vector<CaseCfg> cases = {
            {"nx>ny Dirichlet/Neumann hx>hy", 24, 14, 1.2, 0.28, false},
            {"nx<ny (swap_xy) Dirichlet/Neumann hx<hy", 14, 26, 0.28, 1.3, false},
            {"nx<ny (swap_xy) Pure-Neumann hx!=hy", 12, 22, 0.36, 0.22, true},
        };

        for (const auto& c : cases)
        {
            Geometry2D      geo;
            Domain2DUniform D(c.nx, c.ny, c.lx, c.ly, "D");
            geo.add_domain(&D);
            geo.axis(&D, LocationType::XNegative);
            geo.axis(&D, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D p("p");
            p.set_geometry(geo);
            field2 p_f;
            p.set_center_field(&D, p_f);
            p.set_boundary_type(&D, LocationType::XNegative, c.pure_neumann ? PDEBoundaryType::Neumann : PDEBoundaryType::Dirichlet);
            p.set_boundary_type(&D, LocationType::XPositive, PDEBoundaryType::Neumann);
            p.set_boundary_type(&D, LocationType::YNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&D, LocationType::YPositive, c.pure_neumann ? PDEBoundaryType::Neumann : PDEBoundaryType::Dirichlet);

            std::unordered_map<Domain2DUniform*, field2> exact;
            setup_discrete_exact_problem(geo, p, exact, true);

            ConcatPoissonSolver2D solver(&p);
            solver.solve();

            const double err = max_diff_2d(geo, p.field_map, exact, c.pure_neumann);
            check_le("T1 " + c.name, err, 1.0e-12);
        }
    }

    // -------------------------------------------------------------------------
    // Test 2: 2-domain Y-seam with hx != hy (equal hy across seam)
    // -------------------------------------------------------------------------
    void test_2_two_domain_yseam_anisotropic()
    {
        std::cout << "\n=== Test 2: 2-domain Y-seam with hx != hy (hy_B == hy_T) ===" << std::endl;

        Geometry2D      geo;
        Domain2DUniform B(16, 12, 0.48, 0.12, "B"); // hx=0.03, hy=0.01 -> (hx/hy)^2 = 9
        Domain2DUniform T(16, 20, 0.48, 0.20, "T"); // hx=0.03, hy=0.01 -> (hx/hy)^2 = 9
        geo.connect(&B, LocationType::YPositive, &T);
        geo.axis(&B, LocationType::XNegative);
        geo.axis(&B, LocationType::YNegative);
        geo.check();
        geo.solve_prepare();

        Variable2D p("p");
        p.set_geometry(geo);
        field2 pb, pt;
        p.set_center_field(&B, pb);
        p.set_center_field(&T, pt);

        p.set_boundary_type(&B, LocationType::XNegative, PDEBoundaryType::Neumann);
        p.set_boundary_type(&B, LocationType::XPositive, PDEBoundaryType::Neumann);
        p.set_boundary_type(&B, LocationType::YNegative, PDEBoundaryType::Dirichlet);
        p.set_boundary_type(&B, LocationType::YPositive, PDEBoundaryType::Adjacented);

        p.set_boundary_type(&T, LocationType::XNegative, PDEBoundaryType::Neumann);
        p.set_boundary_type(&T, LocationType::XPositive, PDEBoundaryType::Neumann);
        p.set_boundary_type(&T, LocationType::YNegative, PDEBoundaryType::Adjacented);
        p.set_boundary_type(&T, LocationType::YPositive, PDEBoundaryType::Dirichlet);

        std::unordered_map<Domain2DUniform*, field2> exact;
        setup_discrete_exact_problem(geo, p, exact, true);

        ConcatPoissonSolver2D solver(&p);
        solver.solve();

        const double err = max_diff_2d(geo, p.field_map, exact, false);
        check_le("T2 2-domain Y-seam (hx/hy=3) exactness", err, 1.0e-12);
    }

    // -------------------------------------------------------------------------
    // Test 3: 2-domain unequal normal steps across seam (X-seam, Y-seam, Periodic-X + Y-seam)
    // -------------------------------------------------------------------------
    void test_3_two_domain_unequal_normal_step()
    {
        std::cout << "\n=== Test 3: 2-domain unequal normal steps across seam ===" << std::endl;

        // 3a: X-seam with hx_L != hx_R and hx != hy
        {
            Geometry2D      geo;
            Domain2DUniform L(18, 12, 0.18, 0.24, "L"); // hx=0.01, hy=0.02
            Domain2DUniform R(15, 12, 0.30, 0.24, "R"); // hx=0.02, hy=0.02
            geo.connect(&L, LocationType::XPositive, &R);
            geo.axis(&L, LocationType::XNegative);
            geo.axis(&L, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D p("p");
            p.set_geometry(geo);
            field2 pl, pr;
            p.set_center_field(&L, pl);
            p.set_center_field(&R, pr);

            p.set_boundary_type(&L, LocationType::XNegative, PDEBoundaryType::Dirichlet);
            p.set_boundary_type(&L, LocationType::XPositive, PDEBoundaryType::Adjacented);
            p.set_boundary_type(&L, LocationType::YNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&L, LocationType::YPositive, PDEBoundaryType::Neumann);

            p.set_boundary_type(&R, LocationType::XNegative, PDEBoundaryType::Adjacented);
            p.set_boundary_type(&R, LocationType::XPositive, PDEBoundaryType::Dirichlet);
            p.set_boundary_type(&R, LocationType::YNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&R, LocationType::YPositive, PDEBoundaryType::Neumann);

            std::unordered_map<Domain2DUniform*, field2> exact;
            setup_discrete_exact_problem(geo, p, exact, true);

            ConcatPoissonSolver2D solver(&p);
            solver.solve();

            check_le("T3a 2-domain X-seam (hx_L=0.01, hx_R=0.02, hy=0.02)", max_diff_2d(geo, p.field_map, exact), 1.0e-12);
        }

        // 3b: Y-seam with hy_B != hy_T and hx != hy (leaf has nx > ny so forcing swap_xy=true is tested)
        {
            Geometry2D      geo;
            Domain2DUniform B(20, 10, 0.60, 0.10, "B"); // hx=0.03, hy=0.01 (nx > ny)
            Domain2DUniform T(20, 12, 0.60, 0.24, "T"); // hx=0.03, hy=0.02 (nx > ny)
            geo.connect(&B, LocationType::YPositive, &T);
            geo.axis(&B, LocationType::XNegative);
            geo.axis(&B, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D p("p");
            p.set_geometry(geo);
            field2 pb, pt;
            p.set_center_field(&B, pb);
            p.set_center_field(&T, pt);

            p.set_boundary_type(&B, LocationType::XNegative, PDEBoundaryType::Dirichlet);
            p.set_boundary_type(&B, LocationType::XPositive, PDEBoundaryType::Neumann);
            p.set_boundary_type(&B, LocationType::YNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&B, LocationType::YPositive, PDEBoundaryType::Adjacented);

            p.set_boundary_type(&T, LocationType::XNegative, PDEBoundaryType::Dirichlet);
            p.set_boundary_type(&T, LocationType::XPositive, PDEBoundaryType::Neumann);
            p.set_boundary_type(&T, LocationType::YNegative, PDEBoundaryType::Adjacented);
            p.set_boundary_type(&T, LocationType::YPositive, PDEBoundaryType::Dirichlet);

            std::unordered_map<Domain2DUniform*, field2> exact;
            setup_discrete_exact_problem(geo, p, exact, true);

            ConcatPoissonSolver2D solver(&p);
            solver.solve();

            check_le("T3b 2-domain Y-seam (hy_B=0.01, hy_T=0.02, hx=0.03)", max_diff_2d(geo, p.field_map, exact), 1.0e-12);
        }

        // 3c: Y-seam with hy_B != hy_T and Periodic X (tests periodic leaf fallback)
        {
            Geometry2D      geo;
            Domain2DUniform B(12, 10, 0.24, 0.10, "B"); // hx=0.02, hy=0.01
            Domain2DUniform T(12, 10, 0.24, 0.25, "T"); // hx=0.02, hy=0.025
            geo.connect(&B, LocationType::YPositive, &T);
            geo.axis(&B, LocationType::XNegative);
            geo.axis(&B, LocationType::YNegative);
            geo.check();
            geo.solve_prepare();

            Variable2D p("p");
            p.set_geometry(geo);
            field2 pb, pt;
            p.set_center_field(&B, pb);
            p.set_center_field(&T, pt);

            p.set_boundary_type(&B, LocationType::XNegative, PDEBoundaryType::Periodic);
            p.set_boundary_type(&B, LocationType::XPositive, PDEBoundaryType::Periodic);
            p.set_boundary_type(&B, LocationType::YNegative, PDEBoundaryType::Dirichlet);
            p.set_boundary_type(&B, LocationType::YPositive, PDEBoundaryType::Adjacented);

            p.set_boundary_type(&T, LocationType::XNegative, PDEBoundaryType::Periodic);
            p.set_boundary_type(&T, LocationType::XPositive, PDEBoundaryType::Periodic);
            p.set_boundary_type(&T, LocationType::YNegative, PDEBoundaryType::Adjacented);
            p.set_boundary_type(&T, LocationType::YPositive, PDEBoundaryType::Dirichlet);

            std::unordered_map<Domain2DUniform*, field2> exact;
            setup_discrete_exact_problem(geo, p, exact, true);

            ConcatPoissonSolver2D solver(&p);
            solver.solve();

            check_le("T3c 2-domain Y-seam Periodic-X (hy_B=0.01, hy_T=0.025)", max_diff_2d(geo, p.field_map, exact), 1.0e-12);
        }
    }

    // -------------------------------------------------------------------------
    // Test 4: 4-domain L-tree (depth >= 2) with internal non-root non-leaf node having delta != 0
    //         D1 --(X)--> D2 --(X)--> D3 --(Y)--> D4 (all different spacings)
    // -------------------------------------------------------------------------
    void test_4_deep_tree_internal_node()
    {
        std::cout << "\n=== Test 4: 4-domain multi-level tree (internal node with parent delta != 0) ===" << std::endl;

        Geometry2D      geo;
        Domain2DUniform D1(10, 10, 0.10, 0.15, "D1"); // hx=0.010, hy=0.015
        Domain2DUniform D2(10, 10, 0.20, 0.15, "D2"); // hx=0.020, hy=0.015
        Domain2DUniform D3(12, 10, 0.36, 0.15, "D3"); // hx=0.030, hy=0.015
        Domain2DUniform D4(12, 10, 0.36, 0.25, "D4"); // hx=0.030, hy=0.025
        geo.connect(&D1, LocationType::XPositive, &D2);
        geo.connect(&D2, LocationType::XPositive, &D3);
        geo.connect(&D3, LocationType::YPositive, &D4);
        geo.axis(&D1, LocationType::XNegative);
        geo.axis(&D1, LocationType::YNegative);
        geo.check();
        geo.solve_prepare();

        Variable2D p("p");
        p.set_geometry(geo);
        field2 p1, p2, p3, p4;
        p.set_center_field(&D1, p1);
        p.set_center_field(&D2, p2);
        p.set_center_field(&D3, p3);
        p.set_center_field(&D4, p4);

        auto set_all_neumann_except_adj = [&](Domain2DUniform* dom) {
            for (auto loc : kBoundaryLocations2D)
            {
                if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                    p.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                else
                    p.set_boundary_type(dom, loc, PDEBoundaryType::Neumann);
            }
        };
        for (auto* dom : geo.domains)
            set_all_neumann_except_adj(dom);
        p.set_boundary_type(&D1, LocationType::XNegative, PDEBoundaryType::Dirichlet);
        p.set_boundary_type(&D4, LocationType::YPositive, PDEBoundaryType::Dirichlet);

        std::unordered_map<Domain2DUniform*, field2> exact;
        setup_discrete_exact_problem(geo, p, exact, true);

        ConcatPoissonSolver2D solver(&p);
        solver.solve();

        check_le("T4 4-domain depth-2 tree exactness", max_diff_2d(geo, p.field_map, exact), 1.0e-12);
    }

    // -------------------------------------------------------------------------
    // Test 5: Pure Neumann singular multi-domain with unequal hx, hy + normalizeRhsForNeumannBc
    // -------------------------------------------------------------------------
    void test_5_pure_neumann_anisotropic_multidomain()
    {
        std::cout << "\n=== Test 5: Pure Neumann multi-domain with unequal cell areas ===" << std::endl;

        Geometry2D      geo;
        Domain2DUniform A2(12, 14, 0.24, 0.14, "A2"); // hx=0.02, hy=0.01
        Domain2DUniform A1(16, 14, 0.16, 0.14, "A1"); // hx=0.01, hy=0.01
        Domain2DUniform A3(10, 14, 0.30, 0.14, "A3"); // hx=0.03, hy=0.01
        Domain2DUniform A4(12, 10, 0.24, 0.15, "A4"); // hx=0.02, hy=0.015
        Domain2DUniform A5(12, 12, 0.24, 0.12, "A5"); // hx=0.02, hy=0.01
        geo.connect(&A2, LocationType::XNegative, &A1);
        geo.connect(&A2, LocationType::XPositive, &A3);
        geo.connect(&A2, LocationType::YNegative, &A4);
        geo.connect(&A2, LocationType::YPositive, &A5);
        geo.axis(&A2, LocationType::XNegative);
        geo.axis(&A2, LocationType::YNegative);
        geo.check();
        geo.solve_prepare();

        Variable2D p("p");
        p.set_geometry(geo);
        field2 p1, p2, p3, p4, p5;
        p.set_center_field(&A1, p1);
        p.set_center_field(&A2, p2);
        p.set_center_field(&A3, p3);
        p.set_center_field(&A4, p4);
        p.set_center_field(&A5, p5);

        for (auto* dom : geo.domains)
        {
            for (auto loc : kBoundaryLocations2D)
            {
                if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                    p.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                else
                    p.set_boundary_type(dom, loc, PDEBoundaryType::Neumann);
            }
        }

        // First: exact compatible pure-Neumann problem
        std::unordered_map<Domain2DUniform*, field2> exact;
        setup_discrete_exact_problem(geo, p, exact, true);

        // Add an incompatible constant shift (+0.37) to test area-weighted normalizeRhsForNeumannBc!
        for (auto* dom : geo.domains)
        {
            field2& f = *p.field_map.at(dom);
            for (int i = 0; i < dom->get_nx(); ++i)
                for (int j = 0; j < dom->get_ny(); ++j)
                    f(i, j) += 0.37;
        }
        const double removed_mean = normalizeRhsForNeumannBc(p, geo.domains, p.field_map);
        check_le("T5a area-weighted normalizeRhsForNeumannBc recovers +0.37 shift", std::abs(removed_mean - 0.37), 1.0e-13);

        ConcatPoissonSolver2D solver(&p);
        solver.set_parameter(40, 1.0e-13, 200);
        solver.solve();

        const double err = max_diff_2d(geo, p.field_map, exact, true);
        check_le("T5b 5-domain pure-Neumann anisotropic exactness (up to const)", err, 1.0e-10);
    }

    // -------------------------------------------------------------------------
    // Helper: 5-domain cross-slot NS projection test (rw=1.50 or rw=1.00)
    // -------------------------------------------------------------------------
    void run_cross_slot_ns_test(const std::string& tag,
                                double             lx2,
                                double             ly2,
                                double             arm_len,
                                double             h,
                                TimeScheme2D       scheme,
                                bool               inc_p,
                                int                n_steps)
    {
        const int nx2 = static_cast<int>(lx2 / h);
        const int ny2 = static_cast<int>(ly2 / h);
        const int nx1 = static_cast<int>(arm_len / h);
        const int nx3 = nx1;
        const int ny4 = static_cast<int>(arm_len / h);
        const int ny5 = ny4;

        Geometry2D      geo;
        Domain2DUniform A2(nx2, ny2, lx2, ly2, "A2");
        Domain2DUniform A1(nx1, ny2, arm_len, ly2, "A1");
        Domain2DUniform A3(nx3, ny2, arm_len, ly2, "A3");
        Domain2DUniform A4(nx2, ny4, lx2, arm_len, "A4");
        Domain2DUniform A5(nx2, ny5, lx2, arm_len, "A5");

        geo.connect(&A2, LocationType::XNegative, &A1);
        geo.connect(&A2, LocationType::XPositive, &A3);
        geo.connect(&A2, LocationType::YNegative, &A4);
        geo.connect(&A2, LocationType::YPositive, &A5);
        geo.axis(&A2, LocationType::XNegative);
        geo.axis(&A2, LocationType::YNegative);
        geo.check();
        geo.solve_prepare();

        // 1) Discrete Poisson exactness check on this exact cross-slot geometry
        {
            Variable2D p_test("p_test");
            p_test.set_geometry(geo);
            field2 p1, p2, p3, p4, p5;
            p_test.set_center_field(&A1, p1);
            p_test.set_center_field(&A2, p2);
            p_test.set_center_field(&A3, p3);
            p_test.set_center_field(&A4, p4);
            p_test.set_center_field(&A5, p5);

            for (auto* dom : geo.domains)
            {
                for (auto loc : kBoundaryLocations2D)
                {
                    if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                        p_test.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    else
                        p_test.set_boundary_type(dom, loc, PDEBoundaryType::Neumann);
                }
            }
            p_test.set_boundary_type(&A4, LocationType::YNegative, PDEBoundaryType::Dirichlet);
            p_test.set_boundary_type(&A5, LocationType::YPositive, PDEBoundaryType::Dirichlet);

            std::unordered_map<Domain2DUniform*, field2> exact;
            setup_discrete_exact_problem(geo, p_test, exact, false);

            ConcatPoissonSolver2D solver(&p_test);
            solver.solve();
            check_le(tag + " Poisson exactness", max_diff_2d(geo, p_test.field_map, exact), 1.0e-12);
        }

        // 2) Full ConcatNSSolver2D multi-step projection check
        TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
        PhysicsConfig&       phys_cfg = PhysicsConfig::Get();
        time_cfg.dt                   = 2.0e-4;
        time_cfg.num_iterations       = n_steps;
        time_cfg.corr_iter            = 1;
        phys_cfg.set_Re(100.0);
        phys_cfg.enable_mhd = false;

        Variable2D u("u"), v("v"), p("p");
        u.set_geometry(geo);
        v.set_geometry(geo);
        p.set_geometry(geo);

        field2 u1, u2, u3, u4, u5;
        field2 v1, v2, v3, v4, v5;
        field2 p1, p2, p3, p4, p5;
        u.set_x_edge_field(&A1, u1);
        u.set_x_edge_field(&A2, u2);
        u.set_x_edge_field(&A3, u3);
        u.set_x_edge_field(&A4, u4);
        u.set_x_edge_field(&A5, u5);
        v.set_y_edge_field(&A1, v1);
        v.set_y_edge_field(&A2, v2);
        v.set_y_edge_field(&A3, v3);
        v.set_y_edge_field(&A4, v4);
        v.set_y_edge_field(&A5, v5);
        p.set_center_field(&A1, p1);
        p.set_center_field(&A2, p2);
        p.set_center_field(&A3, p3);
        p.set_center_field(&A4, p4);
        p.set_center_field(&A5, p5);

        auto set_dirichlet_zero = [](Variable2D& var, Domain2DUniform* d, LocationType loc) {
            var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
            var.set_boundary_value(d, loc, 0.0);
        };
        auto set_neumann_zero = [](Variable2D& var, Domain2DUniform* d, LocationType loc) {
            var.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
            var.set_boundary_value(d, loc, 0.0);
        };

        for (auto* dom : geo.domains)
        {
            for (auto loc : kBoundaryLocations2D)
            {
                if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                {
                    u.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    v.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    p.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                }
                else
                {
                    set_dirichlet_zero(u, dom, loc);
                    set_dirichlet_zero(v, dom, loc);
                    set_neumann_zero(p, dom, loc);
                }
            }
        }

        // Parabolic opposed inlets at A1 XNeg (+) and A3 XPos (-)
        u.set_boundary_type(&A1, LocationType::XNegative, PDEBoundaryType::Dirichlet);
        u.set_boundary_value(&A1, LocationType::XNegative, 0.0);
        u.has_boundary_value_map[&A1][LocationType::XNegative] = true;
        u.set_boundary_type(&A3, LocationType::XPositive, PDEBoundaryType::Dirichlet);
        u.set_boundary_value(&A3, LocationType::XPositive, 0.0);
        u.has_boundary_value_map[&A3][LocationType::XPositive] = true;
        for (int j = 0; j < ny2; ++j)
        {
            const double eta                                           = (j + 0.5) / static_cast<double>(ny2);
            const double u_prof                                        = 6.0 * eta * (1.0 - eta);
            u.boundary_value_map[&A1][LocationType::XNegative][j]      = u_prof;
            u.boundary_value_map[&A3][LocationType::XPositive][j]      = -u_prof;
        }

        // Outlets at A4 YNeg and A5 YPos: Neumann velocity, Dirichlet p = 0
        set_neumann_zero(u, &A4, LocationType::YNegative);
        set_neumann_zero(v, &A4, LocationType::YNegative);
        set_dirichlet_zero(p, &A4, LocationType::YNegative);

        set_neumann_zero(u, &A5, LocationType::YPositive);
        set_neumann_zero(v, &A5, LocationType::YPositive);
        set_dirichlet_zero(p, &A5, LocationType::YPositive);

        ConcatPoissonSolver2D p_solver(&p);
        ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
        ns.set_time_scheme(scheme);
        ns.set_incremental_pressure(inc_p);

        for (int step = 0; step < n_steps; ++step)
            ns.solve();

        // Measure discrete divergence on every interior and seam cell (excluding outlet Neumann row A4[:,0] and A5[:,ny5-1])
        double max_div_inner = 0.0;
        double max_div_seam  = 0.0;
        for (auto* dom : geo.domains)
        {
            const field2& uf    = *u.field_map.at(dom);
            const field2& vf    = *v.field_map.at(dom);
            const double* uxpos = u.buffer_map.at(dom).at(LocationType::XPositive);
            const double* vypos = v.buffer_map.at(dom).at(LocationType::YPositive);
            const int     nx    = dom->get_nx();
            const int     ny    = dom->get_ny();
            const double  hx    = dom->get_hx();
            const double  hy    = dom->get_hy();

            const bool adj_xn = (u.boundary_type_map.at(dom).at(LocationType::XNegative) == PDEBoundaryType::Adjacented);
            const bool adj_xp = (u.boundary_type_map.at(dom).at(LocationType::XPositive) == PDEBoundaryType::Adjacented);
            const bool adj_yn = (v.boundary_type_map.at(dom).at(LocationType::YNegative) == PDEBoundaryType::Adjacented);
            const bool adj_yp = (v.boundary_type_map.at(dom).at(LocationType::YPositive) == PDEBoundaryType::Adjacented);

            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    if ((dom == &A4 && j == 0) || (dom == &A5 && j == ny - 1))
                        continue;
                    const double ur  = (i + 1 < nx) ? uf(i + 1, j) : uxpos[j];
                    const double vt  = (j + 1 < ny) ? vf(i, j + 1) : vypos[i];
                    const double div = std::abs((ur - uf(i, j)) / hx + (vt - vf(i, j)) / hy);

                    const bool on_seam =
                        (adj_xn && i == 0) || (adj_xp && i == nx - 1) || (adj_yn && j == 0) || (adj_yp && j == ny - 1);
                    if (on_seam)
                        max_div_seam = std::max(max_div_seam, div);
                    else
                        max_div_inner = std::max(max_div_inner, div);
                }
            }
        }

        // Measure global and 4-seam junction flux conservation
        double q_in_l = 0.0, q_in_r = 0.0, q_a1_a2 = 0.0, q_a3_a2 = 0.0;
        for (int j = 0; j < ny2; ++j)
        {
            q_in_l += u1(0, j) * A1.get_hy();
            q_in_r += -u.buffer_map[&A3][LocationType::XPositive][j] * A3.get_hy();
            q_a1_a2 += u2(0, j) * A2.get_hy();
            q_a3_a2 += -u3(0, j) * A2.get_hy();
        }
        double q_a2_a4 = 0.0, q_a2_a5 = 0.0, q_out_b = 0.0, q_out_t = 0.0;
        for (int i = 0; i < nx2; ++i)
        {
            q_a2_a4 += -v2(i, 0) * A2.get_hx();
            q_a2_a5 += v5(i, 0) * A2.get_hx();
            q_out_b += -v4(i, 1) * A4.get_hx();
            q_out_t += v5(i, ny5 - 1) * A5.get_hx();
        }

        const double flux_glob = std::abs((q_in_l + q_in_r) - (q_out_b + q_out_t));
        const double flux_junc = std::abs((q_a1_a2 + q_a3_a2) - (q_a2_a4 + q_a2_a5));

        check_le(tag + " NS max|div| interior", max_div_inner, 1.0e-12);
        check_le(tag + " NS max|div| 4-seams", max_div_seam, 1.0e-12);
        check_le(tag + " NS global flux imbalance", flux_glob, 1.0e-12);
        check_le(tag + " NS junction flux imbalance", flux_junc, 1.0e-12);
    }

    void test_6_cross_slot_rw1p50_and_rw1p00()
    {
        std::cout << "\n=== Test 6: 5-domain cross-slot rw=1.50 (FE & AB3_AB2+inc) and rw=1.00 ===" << std::endl;

        // rw = 1.50 (lx2 = 2/3, ly2 = 1.0, h = 0.05 -> nx2 = 13, ny2 = 20 -> hx2 = 0.05128 != hy2 = 0.05, hx1 = 0.05)
        run_cross_slot_ns_test("T6a rw=1.50 FE+noninc", 2.0 / 3.0, 1.0, 1.0, 0.05, TimeScheme2D::FE, false, 6);
        run_cross_slot_ns_test("T6b rw=1.50 FE+inc", 2.0 / 3.0, 1.0, 1.0, 0.05, TimeScheme2D::FE, true, 6);
        run_cross_slot_ns_test("T6c rw=1.50 AB3_AB2+inc", 2.0 / 3.0, 1.0, 1.0, 0.05, TimeScheme2D::AB3_AB2, true, 6);

        // Extreme aspect ratio cross-slot (lx2 = 0.47, ly2 = 1.0, h = 0.05 -> nx2=9 -> hx2=0.05222 != hy2=0.05)
        run_cross_slot_ns_test("T6d extreme-aniso AB3_AB2+inc", 0.47, 1.0, 0.8, 0.05, TimeScheme2D::AB3_AB2, true, 6);

        // Strict degeneration rw = 1.00 (hx == hy == 0.05 everywhere)
        run_cross_slot_ns_test("T6e rw=1.00 AB3_AB2+inc", 1.0, 1.0, 1.0, 0.05, TimeScheme2D::AB3_AB2, true, 6);
    }

    // -------------------------------------------------------------------------
    // Test 7: 5-domain cross-slot rw=1.50 Non-Newtonian (Power-Law) + MHD (By=1)
    //         exercises multistep_conv_diff_nonnewton() seam pressure gradient
    // -------------------------------------------------------------------------
    void test_7_cross_slot_rw1p50_nonnewton_mhd()
    {
        std::cout << "\n=== Test 7: 5-domain cross-slot rw=1.50 Non-Newtonian + MHD (AB3_AB2+inc) ===" << std::endl;

        const double lx2     = 2.0 / 3.0;
        const double ly2     = 1.0;
        const double arm_len = 1.0;
        const double h       = 0.05;
        const int    nx2     = static_cast<int>(lx2 / h);
        const int    ny2     = static_cast<int>(ly2 / h);
        const int    nx1     = static_cast<int>(arm_len / h);
        const int    ny4     = static_cast<int>(arm_len / h);

        Geometry2D      geo;
        Domain2DUniform A2(nx2, ny2, lx2, ly2, "A2");
        Domain2DUniform A1(nx1, ny2, arm_len, ly2, "A1");
        Domain2DUniform A3(nx1, ny2, arm_len, ly2, "A3");
        Domain2DUniform A4(nx2, ny4, lx2, arm_len, "A4");
        Domain2DUniform A5(nx2, ny4, lx2, arm_len, "A5");

        geo.connect(&A2, LocationType::XNegative, &A1);
        geo.connect(&A2, LocationType::XPositive, &A3);
        geo.connect(&A2, LocationType::YNegative, &A4);
        geo.connect(&A2, LocationType::YPositive, &A5);
        geo.axis(&A2, LocationType::XNegative);
        geo.axis(&A2, LocationType::YNegative);
        geo.check();
        geo.solve_prepare();

        TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
        PhysicsConfig&       phys_cfg = PhysicsConfig::Get();
        time_cfg.dt                   = 2.0e-4;
        time_cfg.num_iterations       = 6;
        time_cfg.corr_iter            = 1;
        phys_cfg.set_Re(100.0);
        phys_cfg.set_model_type(1);
        phys_cfg.set_power_law_dimensionless(0.017, 0.708, 100.0, 0.00604, true, 0.00345, 0.056);
        phys_cfg.enable_mhd = true;
        phys_cfg.set_Ha(10.0);
        phys_cfg.set_magnetic_field(0.0, 1.0, 0.0);

        Variable2D u("u"), v("v"), p("p"), mu("mu"), tau_xx("tau_xx"), tau_yy("tau_yy"), tau_xy("tau_xy");
        u.set_geometry(geo);
        v.set_geometry(geo);
        p.set_geometry(geo);
        mu.set_geometry(geo);
        tau_xx.set_geometry(geo);
        tau_yy.set_geometry(geo);
        tau_xy.set_geometry(geo);

        field2 u1, u2, u3, u4, u5;
        field2 v1, v2, v3, v4, v5;
        field2 p1, p2, p3, p4, p5;
        field2 mu1, mu2, mu3, mu4, mu5;
        field2 txx1, txx2, txx3, txx4, txx5;
        field2 tyy1, tyy2, tyy3, tyy4, tyy5;
        field2 txy1, txy2, txy3, txy4, txy5;

        u.set_x_edge_field(&A1, u1);
        u.set_x_edge_field(&A2, u2);
        u.set_x_edge_field(&A3, u3);
        u.set_x_edge_field(&A4, u4);
        u.set_x_edge_field(&A5, u5);
        v.set_y_edge_field(&A1, v1);
        v.set_y_edge_field(&A2, v2);
        v.set_y_edge_field(&A3, v3);
        v.set_y_edge_field(&A4, v4);
        v.set_y_edge_field(&A5, v5);
        p.set_center_field(&A1, p1);
        p.set_center_field(&A2, p2);
        p.set_center_field(&A3, p3);
        p.set_center_field(&A4, p4);
        p.set_center_field(&A5, p5);

        mu.set_corner_field(&A1, mu1);
        mu.set_corner_field(&A2, mu2);
        mu.set_corner_field(&A3, mu3);
        mu.set_corner_field(&A4, mu4);
        mu.set_corner_field(&A5, mu5);
        tau_xx.set_center_field(&A1, txx1);
        tau_xx.set_center_field(&A2, txx2);
        tau_xx.set_center_field(&A3, txx3);
        tau_xx.set_center_field(&A4, txx4);
        tau_xx.set_center_field(&A5, txx5);
        tau_yy.set_center_field(&A1, tyy1);
        tau_yy.set_center_field(&A2, tyy2);
        tau_yy.set_center_field(&A3, tyy3);
        tau_yy.set_center_field(&A4, tyy4);
        tau_yy.set_center_field(&A5, tyy5);
        tau_xy.set_corner_field(&A1, txy1);
        tau_xy.set_corner_field(&A2, txy2);
        tau_xy.set_corner_field(&A3, txy3);
        tau_xy.set_corner_field(&A4, txy4);
        tau_xy.set_corner_field(&A5, txy5);

        auto set_dirichlet_zero = [](Variable2D& var, Domain2DUniform* d, LocationType loc) {
            var.set_boundary_type(d, loc, PDEBoundaryType::Dirichlet);
            var.set_boundary_value(d, loc, 0.0);
        };
        auto set_neumann_zero = [](Variable2D& var, Domain2DUniform* d, LocationType loc) {
            var.set_boundary_type(d, loc, PDEBoundaryType::Neumann);
            var.set_boundary_value(d, loc, 0.0);
        };

        for (auto* dom : geo.domains)
        {
            for (auto loc : kBoundaryLocations2D)
            {
                if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                {
                    u.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    v.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    p.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                }
                else
                {
                    set_dirichlet_zero(u, dom, loc);
                    set_dirichlet_zero(v, dom, loc);
                    set_neumann_zero(p, dom, loc);
                }
            }
        }

        u.set_boundary_type(&A1, LocationType::XNegative, PDEBoundaryType::Dirichlet);
        u.set_boundary_value(&A1, LocationType::XNegative, 0.0);
        u.has_boundary_value_map[&A1][LocationType::XNegative] = true;
        u.set_boundary_type(&A3, LocationType::XPositive, PDEBoundaryType::Dirichlet);
        u.set_boundary_value(&A3, LocationType::XPositive, 0.0);
        u.has_boundary_value_map[&A3][LocationType::XPositive] = true;
        for (int j = 0; j < ny2; ++j)
        {
            const double eta                                      = (j + 0.5) / static_cast<double>(ny2);
            const double u_prof                                   = 6.0 * eta * (1.0 - eta);
            u.boundary_value_map[&A1][LocationType::XNegative][j] = u_prof;
            u.boundary_value_map[&A3][LocationType::XPositive][j] = -u_prof;
        }

        set_neumann_zero(u, &A4, LocationType::YNegative);
        set_neumann_zero(v, &A4, LocationType::YNegative);
        set_dirichlet_zero(p, &A4, LocationType::YNegative);

        set_neumann_zero(u, &A5, LocationType::YPositive);
        set_neumann_zero(v, &A5, LocationType::YPositive);
        set_dirichlet_zero(p, &A5, LocationType::YPositive);

        ConcatPoissonSolver2D p_solver(&p);
        ConcatNSSolver2D      ns(&u, &v, &p, &p_solver);
        ns.init_nonnewton(&mu, &tau_xx, &tau_yy, &tau_xy);
        ns.init_mhd();
        ns.set_time_scheme(TimeScheme2D::AB3_AB2);
        ns.set_incremental_pressure(true);

        for (int step = 0; step < 6; ++step)
            ns.solve_nonnewton();

        double max_div_inner = 0.0;
        double max_div_seam  = 0.0;
        for (auto* dom : geo.domains)
        {
            const field2& uf    = *u.field_map.at(dom);
            const field2& vf    = *v.field_map.at(dom);
            const double* uxpos = u.buffer_map.at(dom).at(LocationType::XPositive);
            const double* vypos = v.buffer_map.at(dom).at(LocationType::YPositive);
            const int     nx    = dom->get_nx();
            const int     ny    = dom->get_ny();
            const double  hx    = dom->get_hx();
            const double  hy    = dom->get_hy();

            const bool adj_xn = (u.boundary_type_map.at(dom).at(LocationType::XNegative) == PDEBoundaryType::Adjacented);
            const bool adj_xp = (u.boundary_type_map.at(dom).at(LocationType::XPositive) == PDEBoundaryType::Adjacented);
            const bool adj_yn = (v.boundary_type_map.at(dom).at(LocationType::YNegative) == PDEBoundaryType::Adjacented);
            const bool adj_yp = (v.boundary_type_map.at(dom).at(LocationType::YPositive) == PDEBoundaryType::Adjacented);

            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    if ((dom == &A4 && j == 0) || (dom == &A5 && j == ny - 1))
                        continue;
                    const double ur  = (i + 1 < nx) ? uf(i + 1, j) : uxpos[j];
                    const double vt  = (j + 1 < ny) ? vf(i, j + 1) : vypos[i];
                    const double div = std::abs((ur - uf(i, j)) / hx + (vt - vf(i, j)) / hy);

                    const bool on_seam =
                        (adj_xn && i == 0) || (adj_xp && i == nx - 1) || (adj_yn && j == 0) || (adj_yp && j == ny - 1);
                    if (on_seam)
                        max_div_seam = std::max(max_div_seam, div);
                    else
                        max_div_inner = std::max(max_div_inner, div);
                }
            }
        }

        double q_in = 0.0, q_out = 0.0;
        for (int j = 0; j < ny2; ++j)
            q_in += (u1(0, j) - u.buffer_map[&A3][LocationType::XPositive][j]) * A1.get_hy();
        for (int i = 0; i < nx2; ++i)
            q_out += (-v4(i, 1) + v5(i, ny4 - 1)) * A4.get_hx();

        check_le("T7 rw=1.50 NonNewton+MHD max|div| interior", max_div_inner, 1.0e-12);
        check_le("T7 rw=1.50 NonNewton+MHD max|div| 4-seams", max_div_seam, 1.0e-12);
        check_le("T7 rw=1.50 NonNewton+MHD global flux imbalance", std::abs(q_in - q_out), 1.0e-12);

        phys_cfg.enable_mhd = false;
    }
} // namespace

int main()
{
    test_1_single_domain_anisotropic();
    test_2_two_domain_yseam_anisotropic();
    test_3_two_domain_unequal_normal_step();
    test_4_deep_tree_internal_node();
    test_5_pure_neumann_anisotropic_multidomain();
    test_6_cross_slot_rw1p50_and_rw1p00();
    test_7_cross_slot_rw1p50_nonnewton_mhd();

    std::cout << "\nSummary: " << (g_total_checks - g_failed_checks) << "/" << g_total_checks << " passed."
              << std::endl;
    return (g_failed_checks == 0) ? 0 : 1;
}
