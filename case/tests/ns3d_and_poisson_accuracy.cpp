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
#include "ns/boundary_2d_utils.h"
#include "ns/boundary_3d_utils.h"
#include "ns/ns_solver3d.h"
#include "ns/physical_pe_solver3d.h"
#include "pe/concat/concat_solver2d.h"
#include "pe/concat/concat_solver3d.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace
{
    int g_total_checks  = 0;
    int g_failed_checks = 0;

    void check_le(const std::string& label, double val, double tol)
    {
        ++g_total_checks;
        const bool ok = std::isfinite(val) && (val <= tol);
        if (!ok)
            ++g_failed_checks;
        std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << std::left << std::setw(58) << label << " val="
                  << std::scientific << std::setprecision(4) << val << "  tol=" << tol << std::endl;
    }

    void check_in_range(const std::string& label, double val, double lo, double hi)
    {
        ++g_total_checks;
        const bool ok = std::isfinite(val) && (val >= lo) && (val <= hi);
        if (!ok)
            ++g_failed_checks;
        std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << std::left << std::setw(58) << label << " val="
                  << std::scientific << std::setprecision(4) << val << "  range=[" << lo << ", " << hi << "]"
                  << std::endl;
    }

    double field3_mean(const field3& f)
    {
        double sum = 0.0;
        for (int i = 0; i < f.get_nx(); ++i)
            for (int j = 0; j < f.get_ny(); ++j)
                for (int k = 0; k < f.get_nz(); ++k)
                    sum += f(i, j, k);
        return sum / static_cast<double>(f.get_size_n());
    }

    double centered_max_diff(const field3& a, const field3& b)
    {
        const double ma = field3_mean(a);
        const double mb = field3_mean(b);
        double       md = 0.0;
        for (int i = 0; i < a.get_nx(); ++i)
            for (int j = 0; j < a.get_ny(); ++j)
                for (int k = 0; k < a.get_nz(); ++k)
                    md = std::max(md, std::abs((a(i, j, k) - ma) - (b(i, j, k) - mb)));
        return md;
    }

    // Apply the exact discrete 7-point Laplacian on a single 3D domain with
    // homogeneous Neumann or Periodic BCs along each axis.
    void apply_discrete_laplacian_3d(const field3&   u,
                                     field3&         Lu,
                                     double          hx,
                                     double          hy,
                                     double          hz,
                                     PDEBoundaryType x_bc,
                                     PDEBoundaryType y_bc,
                                     PDEBoundaryType z_bc)
    {
        const int nx = u.get_nx();
        const int ny = u.get_ny();
        const int nz = u.get_nz();

        auto idx_m = [](int i, int n, PDEBoundaryType bc) {
            if (i > 0)
                return i - 1;
            return (bc == PDEBoundaryType::Periodic) ? (n - 1) : 0;
        };
        auto idx_p = [](int i, int n, PDEBoundaryType bc) {
            if (i + 1 < n)
                return i + 1;
            return (bc == PDEBoundaryType::Periodic) ? 0 : (n - 1);
        };

        for (int i = 0; i < nx; ++i)
        {
            const int im = idx_m(i, nx, x_bc);
            const int ip = idx_p(i, nx, x_bc);
            for (int j = 0; j < ny; ++j)
            {
                const int jm = idx_m(j, ny, y_bc);
                const int jp = idx_p(j, ny, y_bc);
                for (int k = 0; k < nz; ++k)
                {
                    const int km = idx_m(k, nz, z_bc);
                    const int kp = idx_p(k, nz, z_bc);
                    Lu(i, j, k)  = (u(im, j, k) - 2.0 * u(i, j, k) + u(ip, j, k)) / (hx * hx) +
                                  (u(i, jm, k) - 2.0 * u(i, j, k) + u(i, jp, k)) / (hy * hy) +
                                  (u(i, j, km) - 2.0 * u(i, j, k) + u(i, j, kp)) / (hz * hz);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Slice 1: Seam 1 — PoissonSolver3D with Periodic X and no-Dirichlet Y/Z
    // Catches ChasingMethod3D::chasing() missing `&& j == (ny - 1)` in the
    // periodic singular-mode check, which corrupts all kz=0, ky!=0 modes.
    // -------------------------------------------------------------------------
    void run_slice_1_poisson3d_periodic_singular()
    {
        std::cout << "\n=== Slice 1: PoissonSolver3D Periodic-X + No-Dirichlet Y/Z ===" << std::endl;

        auto solve_case = [](int                                            nx,
                             int                                            ny,
                             int                                            nz,
                             PDEBoundaryType                                y_bc,
                             PDEBoundaryType                                z_bc,
                             const std::function<double(double, double, double)>& p_exact_fn,
                             const std::function<double(double, double, double)>& f_cont_fn,
                             double&                                        discrete_err,
                             double&                                        cont_err) {
            const double hx = 1.0 / nx;
            const double hy = 1.0 / ny;
            const double hz = 1.0 / nz;

            Geometry3D      geo;
            Domain3DUniform D(nx, ny, nz, 1.0, 1.0, 1.0, "D");
            geo.add_domain(&D);
            geo.set_global_spatial_step(hx, hy, hz);
            geo.axis(&D, LocationType::XNegative);
            geo.axis(&D, LocationType::YNegative);
            geo.axis(&D, LocationType::ZNegative);

            Variable3D p("p");
            p.set_geometry(geo);
            field3 p_field;
            p.set_center_field(&D, p_field);

            p.set_boundary_type(&D, LocationType::XNegative, PDEBoundaryType::Periodic);
            p.set_boundary_type(&D, LocationType::XPositive, PDEBoundaryType::Periodic);
            p.set_boundary_type(&D, LocationType::YNegative, y_bc);
            p.set_boundary_type(&D, LocationType::YPositive, y_bc);
            p.set_boundary_type(&D, LocationType::ZNegative, z_bc);
            p.set_boundary_type(&D, LocationType::ZPositive, z_bc);

            field3 p_exact(nx, ny, nz);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    for (int k = 0; k < nz; ++k)
                        p_exact(i, j, k) = p_exact_fn((i + 0.5) * hx, (j + 0.5) * hy, (k + 0.5) * hz);

            ConcatPoissonSolver3D solver(&p);

            // (1) Discrete exactness check: RHS = L_h(p_exact)
            apply_discrete_laplacian_3d(p_exact, p_field, hx, hy, hz, PDEBoundaryType::Periodic, y_bc, z_bc);
            solver.solve();
            discrete_err = centered_max_diff(p_field, p_exact);

            // (2) Continuous PDE error check: RHS = laplacian(p_exact)
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    for (int k = 0; k < nz; ++k)
                        p_field(i, j, k) = f_cont_fn((i + 0.5) * hx, (j + 0.5) * hy, (k + 0.5) * hz);
            normalizeRhsForNeumannBc(p, geo.domains, p.field_map);
            solver.solve();
            cont_err = centered_max_diff(p_field, p_exact);
        };

        // S1a: Periodic X, Neumann Y, Neumann Z.
        // Includes z-independent modes cos(pi*y) and cos(2*pi*x)*cos(pi*y) (kz = 0, ky != 0).
        auto p_pnn = [](double x, double y, double z) {
            return std::cos(pi * y) + 0.7 * std::cos(2.0 * pi * x) * std::cos(pi * y) +
                   0.5 * std::cos(2.0 * pi * x) * std::cos(pi * y) * std::cos(pi * z);
        };
        auto f_pnn = [](double x, double y, double z) {
            const double pi2 = pi * pi;
            return -pi2 * std::cos(pi * y) - 0.7 * (5.0 * pi2) * std::cos(2.0 * pi * x) * std::cos(pi * y) -
                   0.5 * (6.0 * pi2) * std::cos(2.0 * pi * x) * std::cos(pi * y) * std::cos(pi * z);
        };

        double d_err_16 = 0.0, c_err_8 = 0.0, c_err_16 = 0.0, c_err_32 = 0.0, dummy = 0.0;
        solve_case(8, 8, 8, PDEBoundaryType::Neumann, PDEBoundaryType::Neumann, p_pnn, f_pnn, dummy, c_err_8);
        solve_case(16, 16, 16, PDEBoundaryType::Neumann, PDEBoundaryType::Neumann, p_pnn, f_pnn, d_err_16, c_err_16);
        solve_case(32, 32, 32, PDEBoundaryType::Neumann, PDEBoundaryType::Neumann, p_pnn, f_pnn, dummy, c_err_32);
        const double order_pnn = std::log2(c_err_16 / c_err_32);

        check_le("S1a: P-N-N 3D Poisson discrete exactness (16^3)", d_err_16, 1.0e-12);
        check_in_range("S1a: P-N-N 3D Poisson 2nd-order convergence (16->32)", order_pnn, 1.95, 2.05);

        // S1b: Triply-Periodic (P-P-P) on 16^3 and 32^3.
        auto p_ppp = [](double x, double y, double z) {
            return std::cos(2.0 * pi * y) + 0.6 * std::cos(2.0 * pi * x) * std::sin(2.0 * pi * y) +
                   0.4 * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y) * std::cos(2.0 * pi * z);
        };
        auto f_ppp = [](double x, double y, double z) {
            const double k2 = 4.0 * pi * pi;
            return -k2 * std::cos(2.0 * pi * y) - 0.6 * (2.0 * k2) * std::cos(2.0 * pi * x) * std::sin(2.0 * pi * y) -
                   0.4 * (3.0 * k2) * std::sin(2.0 * pi * x) * std::cos(2.0 * pi * y) * std::cos(2.0 * pi * z);
        };

        double d_ppp_16 = 0.0, c_ppp_16 = 0.0, c_ppp_32 = 0.0;
        solve_case(16, 16, 16, PDEBoundaryType::Periodic, PDEBoundaryType::Periodic, p_ppp, f_ppp, d_ppp_16, c_ppp_16);
        solve_case(32, 32, 32, PDEBoundaryType::Periodic, PDEBoundaryType::Periodic, p_ppp, f_ppp, dummy, c_ppp_32);
        const double order_ppp = std::log2(c_ppp_16 / c_ppp_32);

        check_le("S1b: P-P-P 3D Poisson discrete exactness (16^3)", d_ppp_16, 1.0e-12);
        check_in_range("S1b: P-P-P 3D Poisson 2nd-order convergence (16->32)", order_ppp, 1.95, 2.05);
    }

    // -------------------------------------------------------------------------
    // Slice 2: Seam 1 — Non-periodic ChasingMethod3D/2D (D-D, N-N, D-N, N-D)
    // Verifies exact discrete solvability across all non-periodic X-BC pairs
    // before and after switching to chasing_standard_with_precompute().
    // -------------------------------------------------------------------------
    void run_slice_2_chasing_precompute()
    {
        std::cout << "\n=== Slice 2: ChasingMethod3D & 2D Non-Periodic BC Matrix ===" << std::endl;

        const std::vector<std::pair<PDEBoundaryType, PDEBoundaryType>> x_bc_pairs = {
            {PDEBoundaryType::Dirichlet, PDEBoundaryType::Dirichlet},
            {PDEBoundaryType::Neumann, PDEBoundaryType::Neumann},
            {PDEBoundaryType::Dirichlet, PDEBoundaryType::Neumann},
            {PDEBoundaryType::Neumann, PDEBoundaryType::Dirichlet},
        };
        const std::vector<std::string> names = {"DD", "NN", "DN", "ND"};

        // 3D check on 12x10x8 with non-trivial smooth field and exact discrete RHS
        for (size_t idx = 0; idx < x_bc_pairs.size(); ++idx)
        {
            const auto   xneg_bc = x_bc_pairs[idx].first;
            const auto   xpos_bc = x_bc_pairs[idx].second;
            const int    nx = 12, ny = 10, nz = 8;
            const double hx = 1.0 / nx, hy = 1.0 / ny, hz = 1.0 / nz;

            Geometry3D      geo;
            Domain3DUniform D(nx, ny, nz, 1.0, 1.0, 1.0, "D");
            geo.add_domain(&D);
            geo.set_global_spatial_step(hx, hy, hz);
            geo.axis(&D, LocationType::XNegative);
            geo.axis(&D, LocationType::YNegative);
            geo.axis(&D, LocationType::ZNegative);

            Variable3D p("p");
            p.set_geometry(geo);
            field3 p_field;
            p.set_center_field(&D, p_field);

            p.set_boundary_type(&D, LocationType::XNegative, xneg_bc);
            p.set_boundary_type(&D, LocationType::XPositive, xpos_bc);
            p.set_boundary_type(&D, LocationType::YNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&D, LocationType::YPositive, PDEBoundaryType::Neumann);
            p.set_boundary_type(&D, LocationType::ZNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&D, LocationType::ZPositive, PDEBoundaryType::Neumann);

            field3 p_exact(nx, ny, nz);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    for (int k = 0; k < nz; ++k)
                    {
                        const double x = (i + 0.5) * hx;
                        const double y = (j + 0.5) * hy;
                        const double z = (k + 0.5) * hz;
                        p_exact(i, j, k) =
                            std::sin(1.7 * x + 0.2) * std::cos(pi * y) + 0.4 * std::cos(2.3 * x) * std::cos(pi * z);
                    }

            // Compute exact discrete RHS matching PoissonSolver3D + boundary_assembly conventions:
            // Dirichlet ghost is stored directly in buffer (cell center across boundary),
            // Neumann buffer stores normal derivative g_n with +/- g_n / h.
            field2& bxn = *p.buffer_map[&D][LocationType::XNegative];
            field2& bxp = *p.buffer_map[&D][LocationType::XPositive];
            for (int j = 0; j < ny; ++j)
            {
                for (int k = 0; k < nz; ++k)
                {
                    bxn(j, k) = (xneg_bc == PDEBoundaryType::Dirichlet) ? (0.3 * std::cos(pi * (j + 0.5) * hy)) : 0.0;
                    bxp(j, k) = (xpos_bc == PDEBoundaryType::Dirichlet) ? (-0.2 * std::cos(pi * (k + 0.5) * hz)) : 0.0;
                }
            }

            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    const int jm = (j == 0) ? 0 : j - 1;
                    const int jp = (j == ny - 1) ? ny - 1 : j + 1;
                    for (int k = 0; k < nz; ++k)
                    {
                        const int    km  = (k == 0) ? 0 : k - 1;
                        const int    kp  = (k == nz - 1) ? nz - 1 : k + 1;
                        const double u_m = (i == 0) ? ((xneg_bc == PDEBoundaryType::Dirichlet) ? bxn(j, k) : p_exact(0, j, k))
                                                    : p_exact(i - 1, j, k);
                        const double u_p = (i == nx - 1)
                                               ? ((xpos_bc == PDEBoundaryType::Dirichlet) ? bxp(j, k) : p_exact(nx - 1, j, k))
                                               : p_exact(i + 1, j, k);
                        p_field(i, j, k) = (u_m - 2.0 * p_exact(i, j, k) + u_p) / (hx * hx) +
                                           (p_exact(i, jm, k) - 2.0 * p_exact(i, j, k) + p_exact(i, jp, k)) / (hy * hy) +
                                           (p_exact(i, j, km) - 2.0 * p_exact(i, j, k) + p_exact(i, j, kp)) / (hz * hz);
                    }
                }
            }

            ConcatPoissonSolver3D solver(&p);
            solver.solve();

            double err = 0.0;
            if (xneg_bc == PDEBoundaryType::Neumann && xpos_bc == PDEBoundaryType::Neumann)
                err = centered_max_diff(p_field, p_exact);
            else
            {
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        for (int k = 0; k < nz; ++k)
                            err = std::max(err, std::abs(p_field(i, j, k) - p_exact(i, j, k)));
            }
            check_le("S2a: 3D Poisson discrete exactness X=" + names[idx], err, 1.0e-12);
        }

        // 2D check on 16x12 across all 4 non-periodic X-BC pairs
        for (size_t idx = 0; idx < x_bc_pairs.size(); ++idx)
        {
            const auto   xneg_bc = x_bc_pairs[idx].first;
            const auto   xpos_bc = x_bc_pairs[idx].second;
            const int    nx = 16, ny = 12;
            const double hx = 1.0 / nx, hy = 1.0 / ny;

            Geometry2D      geo;
            Domain2DUniform D(nx, ny, 1.0, 1.0, "D");
            geo.add_domain(&D);
            geo.set_global_spatial_step(hx, hy);
            geo.axis(&D, LocationType::XNegative);
            geo.axis(&D, LocationType::YNegative);

            Variable2D p("p");
            p.set_geometry(geo);
            field2 p_field;
            p.set_center_field(&D, p_field);

            p.set_boundary_type(&D, LocationType::XNegative, xneg_bc);
            p.set_boundary_type(&D, LocationType::XPositive, xpos_bc);
            p.set_boundary_type(&D, LocationType::YNegative, PDEBoundaryType::Neumann);
            p.set_boundary_type(&D, LocationType::YPositive, PDEBoundaryType::Neumann);

            field2 p_exact(nx, ny);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    p_exact(i, j) = std::sin(1.9 * (i + 0.5) * hx + 0.1) * std::cos(pi * (j + 0.5) * hy) +
                                    0.3 * std::cos(2.5 * (i + 0.5) * hx);

            double* bxn = p.buffer_map[&D][LocationType::XNegative];
            double* bxp = p.buffer_map[&D][LocationType::XPositive];
            for (int j = 0; j < ny; ++j)
            {
                bxn[j] = (xneg_bc == PDEBoundaryType::Dirichlet) ? (0.25 * std::cos(pi * (j + 0.5) * hy)) : 0.0;
                bxp[j] = (xpos_bc == PDEBoundaryType::Dirichlet) ? (-0.15 * std::cos(2.0 * pi * (j + 0.5) * hy)) : 0.0;
            }

            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    const int    jm  = (j == 0) ? 0 : j - 1;
                    const int    jp  = (j == ny - 1) ? ny - 1 : j + 1;
                    const double u_m = (i == 0) ? ((xneg_bc == PDEBoundaryType::Dirichlet) ? bxn[j] : p_exact(0, j))
                                                : p_exact(i - 1, j);
                    const double u_p = (i == nx - 1)
                                           ? ((xpos_bc == PDEBoundaryType::Dirichlet) ? bxp[j] : p_exact(nx - 1, j))
                                           : p_exact(i + 1, j);
                    p_field(i, j) = (u_m - 2.0 * p_exact(i, j) + u_p) / (hx * hx) +
                                    (p_exact(i, jm) - 2.0 * p_exact(i, j) + p_exact(i, jp)) / (hy * hy);
                }
            }

            ConcatPoissonSolver2D solver(&p);
            solver.solve();

            double err = 0.0;
            if (xneg_bc == PDEBoundaryType::Neumann && xpos_bc == PDEBoundaryType::Neumann)
            {
                double ma = 0.0, mb = 0.0;
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                    {
                        ma += p_field(i, j);
                        mb += p_exact(i, j);
                    }
                ma /= (nx * ny);
                mb /= (nx * ny);
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        err = std::max(err, std::abs((p_field(i, j) - ma) - (p_exact(i, j) - mb)));
            }
            else
            {
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        err = std::max(err, std::abs(p_field(i, j) - p_exact(i, j)));
            }
            check_le("S2b: 2D Poisson discrete exactness X=" + names[idx], err, 1.0e-12);
        }
    }

    // Helper: set uniform constant Dirichlet BC on a 3D variable face.
    void set_const_dirichlet_3d(Variable3D& var, Domain3DUniform* dom, LocationType loc, double val)
    {
        auto dom_it = var.boundary_value_map.find(dom);
        if (dom_it != var.boundary_value_map.end())
        {
            auto loc_it = dom_it->second.find(loc);
            if (loc_it != dom_it->second.end() && loc_it->second != nullptr)
            {
                delete loc_it->second;
                loc_it->second = nullptr;
            }
        }
        var.set_boundary_type(dom, loc, PDEBoundaryType::Dirichlet);
        var.set_boundary_value(dom, loc, val);
        var.has_boundary_value_map[dom][loc] = true;
    }

    // Helper: set homogeneous Neumann BC on a 3D variable face.
    void set_neumann_zero_3d(Variable3D& var, Domain3DUniform* dom, LocationType loc)
    {
        auto dom_it = var.boundary_value_map.find(dom);
        if (dom_it != var.boundary_value_map.end())
        {
            auto loc_it = dom_it->second.find(loc);
            if (loc_it != dom_it->second.end() && loc_it->second != nullptr)
            {
                delete loc_it->second;
                loc_it->second = nullptr;
            }
        }
        var.set_boundary_type(dom, loc, PDEBoundaryType::Neumann);
        var.set_boundary_value(dom, loc, 0.0);
        var.has_boundary_value_map[dom][loc] = false;
    }

    // -------------------------------------------------------------------------
    // Slice 3: Seam 2 — ConcatNSSolver3D diag/nondiag shared corner-edge sync
    //   S3a: 5-domain Y-Z cross-slot with exact y- and z-reflection symmetry
    //        (D->ZPos->C->YNeg->L directly hits w_corner_x_map diagonal edge)
    //        plus domain-order invariance (catches single-pass stale corner read).
    //   S3b: 1-domain vs 2-domain split along X, Y, and Z with free-slip walls
    //        (non-zero tangential velocities on flat walls crossing the seam).
    // -------------------------------------------------------------------------
    void run_slice_3_ns3d_shared_edges()
    {
        std::cout << "\n=== Slice 3: ConcatNSSolver3D Shared Diag & Flat-Wall Edge Sync ===" << std::endl;

        TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
        PhysicsConfig&       phys_cfg = PhysicsConfig::Get();
        time_cfg.dt                   = 2.0e-3;
        time_cfg.num_iterations       = 1;
        time_cfg.corr_iter            = 1;
        phys_cfg.set_nu(0.05);

        // S3a: 5-domain Y-Z cross-slot (each block 6x6x6, h = 1/6)
        auto run_yz_cross5 = [](bool reverse_order, double& max_v_sym_err, double& max_w_sym_err, double& max_div,
                                double& diag_corner_err, field3& out_v_R, field3& out_w_R) {
            const int    n = 6;
            const double h = 1.0 / n;

            Geometry3D      geo;
            Domain3DUniform C(n, n, n, 1.0, 1.0, 1.0, "C");
            Domain3DUniform L(n, n, n, 1.0, 1.0, 1.0, "L"); // YNegative of C
            Domain3DUniform R(n, n, n, 1.0, 1.0, 1.0, "R"); // YPositive of C
            Domain3DUniform D(n, n, n, 1.0, 1.0, 1.0, "D"); // ZNegative of C
            Domain3DUniform U(n, n, n, 1.0, 1.0, 1.0, "U"); // ZPositive of C

            if (!reverse_order)
            {
                geo.connect(&C, LocationType::YNegative, &L);
                geo.connect(&C, LocationType::YPositive, &R);
                geo.connect(&C, LocationType::ZNegative, &D);
                geo.connect(&C, LocationType::ZPositive, &U);
            }
            else
            {
                // Register R and U BEFORE C so R is visited before C in geo.domains.
                geo.connect(&R, LocationType::YNegative, &C);
                geo.connect(&U, LocationType::ZNegative, &C);
                geo.connect(&D, LocationType::ZPositive, &C);
                geo.connect(&L, LocationType::YPositive, &C);
            }
            geo.set_global_spatial_step(h, h, h);
            geo.axis(&L, LocationType::YNegative);
            geo.axis(&D, LocationType::ZNegative);
            geo.axis(&C, LocationType::XNegative);

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);

            field3 uC, uL, uR, uD, uU, vC, vL, vR, vD, vU, wC, wL, wR, wD, wU, pC, pL, pR, pD, pU;
            u.set_x_face_center_field(&C, uC);
            u.set_x_face_center_field(&L, uL);
            u.set_x_face_center_field(&R, uR);
            u.set_x_face_center_field(&D, uD);
            u.set_x_face_center_field(&U, uU);
            v.set_y_face_center_field(&C, vC);
            v.set_y_face_center_field(&L, vL);
            v.set_y_face_center_field(&R, vR);
            v.set_y_face_center_field(&D, vD);
            v.set_y_face_center_field(&U, vU);
            w.set_z_face_center_field(&C, wC);
            w.set_z_face_center_field(&L, wL);
            w.set_z_face_center_field(&R, wR);
            w.set_z_face_center_field(&D, wD);
            w.set_z_face_center_field(&U, wU);
            p.set_center_field(&C, pC);
            p.set_center_field(&L, pL);
            p.set_center_field(&R, pR);
            p.set_center_field(&D, pD);
            p.set_center_field(&U, pU);

            const std::vector<Domain3DUniform*> doms = {&C, &L, &R, &D, &U};
            const LocationType                  locs[6] = {LocationType::XNegative,
                                                           LocationType::XPositive,
                                                           LocationType::YNegative,
                                                           LocationType::YPositive,
                                                           LocationType::ZNegative,
                                                           LocationType::ZPositive};
            for (auto* d : doms)
            {
                for (auto loc : locs)
                {
                    if (geo.adjacency.count(d) && geo.adjacency[d].count(loc))
                        continue;
                    set_const_dirichlet_3d(u, d, loc, 0.0);
                    set_const_dirichlet_3d(v, d, loc, 0.0);
                    set_const_dirichlet_3d(w, d, loc, 0.0);
                    set_neumann_zero_3d(p, d, loc);
                }
            }

            // Symmetric opposed inlets at L:YNegative (v=+1) and R:YPositive (v=-1),
            // free-slip top/bottom Z walls on L/R (so v_ijk + v_kp1 != 0 at ZPositive),
            // symmetric open outlets at D:ZNegative and U:ZPositive (p=0, Neumann velocity).
            set_const_dirichlet_3d(v, &L, LocationType::YNegative, 1.0);
            set_const_dirichlet_3d(v, &R, LocationType::YPositive, -1.0);
            set_neumann_zero_3d(v, &L, LocationType::ZNegative);
            set_neumann_zero_3d(v, &L, LocationType::ZPositive);
            set_neumann_zero_3d(v, &R, LocationType::ZNegative);
            set_neumann_zero_3d(v, &R, LocationType::ZPositive);

            set_neumann_zero_3d(u, &D, LocationType::ZNegative);
            set_neumann_zero_3d(v, &D, LocationType::ZNegative);
            set_neumann_zero_3d(w, &D, LocationType::ZNegative);
            set_const_dirichlet_3d(p, &D, LocationType::ZNegative, 0.0);

            set_neumann_zero_3d(u, &U, LocationType::ZPositive);
            set_neumann_zero_3d(v, &U, LocationType::ZPositive);
            set_neumann_zero_3d(w, &U, LocationType::ZPositive);
            set_const_dirichlet_3d(p, &U, LocationType::ZPositive, 0.0);

            // Seed a smooth symmetric non-zero initial field so diagonal corner edges
            // around C/L/R/D/U carry distinct non-zero values from step 1.
            auto init_sym = [&](Domain3DUniform* d) {
                const double ox = d->get_offset_x();
                const double oy = d->get_offset_y();
                const double oz = d->get_offset_z();
                field3&      uf = *u.field_map[d];
                field3&      vf = *v.field_map[d];
                field3&      wf = *w.field_map[d];
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        for (int k = 0; k < n; ++k)
                        {
                            const double xu = ox + i * h;
                            const double yc = oy + (j + 0.5) * h - 1.5;
                            const double zc = oz + (k + 0.5) * h - 1.5;
                            const double xc = ox + (i + 0.5) * h;
                            const double yv = oy + j * h - 1.5;
                            const double zw = oz + k * h - 1.5;
                            uf(i, j, k)     = 0.2 * std::sin(pi * xu) * std::cos(0.5 * yc) * std::cos(0.5 * zc);
                            vf(i, j, k)     = -0.6 * std::sin(pi * xc) * std::sin(0.8 * yv) * std::cos(0.7 * zc);
                            wf(i, j, k)     = 0.6 * std::sin(pi * xc) * std::cos(0.7 * yc) * std::sin(0.8 * zw);
                        }
            };
            for (auto* d : doms)
                init_sym(d);

            ConcatPoissonSolver3D p_solver(&p);
            p_solver.set_parameter(20, 1e-12, 100);
            ConcatNSSolver3D ns(&u, &v, &w, &p, &p_solver);

            for (int step = 0; step < 5; ++step)
                ns.solve();

            // Check y-reflection symmetry on D
            max_w_sym_err = 0.0;
            max_v_sym_err = 0.0;
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j)
                {
                    for (int k = 0; k < n; ++k)
                    {
                        max_w_sym_err = std::max(max_w_sym_err, std::abs(wD(i, j, k) - wD(i, n - 1 - j, k)));
                        if (j >= 1)
                            max_v_sym_err = std::max(max_v_sym_err, std::abs(vD(i, j, k) + vD(i, n - j, k)));
                    }
                }
            }

            // Check Variable3D public boundary contract after solve():
            // 1) D's corner_x_map for w represents w(i, j=-1, k=nz) = w_L(i, ny-1, 0).
            // 2) R's corner_x_map for w represents w(i, j=-1, k=nz) = w_U(i, ny-1, 0).
            diag_corner_err = 0.0;
            for (int i = 0; i < n; ++i)
            {
                diag_corner_err = std::max(diag_corner_err, std::abs(w.corner_x_map[&D][i] - wL(i, n - 1, 0)));
                diag_corner_err = std::max(diag_corner_err, std::abs(w.corner_x_map[&R][i] - wU(i, n - 1, 0)));
            }

            // Check divergence on C
            max_div = 0.0;
            for (int i = 0; i < n - 1; ++i)
                for (int j = 0; j < n - 1; ++j)
                    for (int k = 0; k < n - 1; ++k)
                    {
                        const double div = (uC(i + 1, j, k) - uC(i, j, k)) / h + (vC(i, j + 1, k) - vC(i, j, k)) / h +
                                           (wC(i, j, k + 1) - wC(i, j, k)) / h;
                        max_div = std::max(max_div, std::abs(div));
                    }

            out_v_R = vR;
            out_w_R = wR;
        };

        double w_sym_fwd = 0.0, v_sym_fwd = 0.0, div_fwd = 0.0, diag_err_fwd = 0.0;
        double w_sym_rev = 0.0, v_sym_rev = 0.0, div_rev = 0.0, diag_err_rev = 0.0;
        field3 vR_fwd(6, 6, 6), wR_fwd(6, 6, 6), vR_rev(6, 6, 6), wR_rev(6, 6, 6);
        run_yz_cross5(false, v_sym_fwd, w_sym_fwd, div_fwd, diag_err_fwd, vR_fwd, wR_fwd);
        run_yz_cross5(true, v_sym_rev, w_sym_rev, div_rev, diag_err_rev, vR_rev, wR_rev);

        double order_diff_v = 0.0, order_diff_w = 0.0;
        for (int i = 0; i < vR_fwd.get_nx(); ++i)
            for (int j = 0; j < vR_fwd.get_ny(); ++j)
                for (int k = 0; k < vR_fwd.get_nz(); ++k)
                {
                    order_diff_v = std::max(order_diff_v, std::abs(vR_fwd(i, j, k) - vR_rev(i, j, k)));
                    order_diff_w = std::max(order_diff_w, std::abs(wR_fwd(i, j, k) - wR_rev(i, j, k)));
                }

        check_le("S3a: Y-Z cross5 corner_x_map[D,R] exact (fwd)", diag_err_fwd, 1.0e-14);
        check_le("S3a: Y-Z cross5 corner_x_map[D,R] exact (rev)", diag_err_rev, 1.0e-14);
        check_le("S3a: Y-Z cross5 domain-order invariance max|dv_R|", order_diff_v, 1.0e-11);
        check_le("S3a: Y-Z cross5 domain-order invariance max|dw_R|", order_diff_w, 1.0e-11);
        check_le("S3a: Y-Z cross5 y-symmetry of w on D", w_sym_fwd, 1.0e-11);
        check_le("S3a: Y-Z cross5 y-symmetry of v on D", v_sym_fwd, 1.0e-11);
        check_le("S3a: Y-Z cross5 center divergence max|div u|", div_fwd, 1.0e-10);

        // S3b: 1-domain vs 2-domain split along X, Y, and Z with Neumann (free-slip)
        // side walls so tangential velocity is non-zero along flat walls crossing the seam.
        auto compare_1d_vs_2d_split = [](int axis) {
            const int    n  = 6;
            const double h  = 1.0 / n;
            const int    nx = (axis == 0) ? 2 * n : n;
            const int    ny = (axis == 1) ? 2 * n : n;
            const int    nz = (axis == 2) ? 2 * n : n;

            auto init_vel = [h](Variable3D& u, Variable3D& v, Variable3D& w, Domain3DUniform* d) {
                const double ox = d->get_offset_x();
                const double oy = d->get_offset_y();
                const double oz = d->get_offset_z();
                field3&      uf = *u.field_map[d];
                field3&      vf = *v.field_map[d];
                field3&      wf = *w.field_map[d];
                for (int i = 0; i < d->get_nx(); ++i)
                    for (int j = 0; j < d->get_ny(); ++j)
                        for (int k = 0; k < d->get_nz(); ++k)
                        {
                            const double xu = ox + i * h, xc = ox + (i + 0.5) * h;
                            const double yv = oy + j * h, yc = oy + (j + 0.5) * h;
                            const double zw = oz + k * h, zc = oz + (k + 0.5) * h;
                            uf(i, j, k) = 0.8 + 0.3 * std::cos(pi * xu) * std::cos(pi * yc) + 0.2 * std::cos(pi * zc);
                            vf(i, j, k) = -0.5 + 0.25 * std::cos(pi * xc) * std::cos(pi * yv) + 0.2 * std::cos(pi * zc);
                            wf(i, j, k) = 0.6 + 0.2 * std::cos(pi * xc) * std::cos(pi * yc) + 0.3 * std::cos(pi * zw);
                        }
            };

            auto set_free_slip_box = [](Geometry3D& geo, Variable3D& u, Variable3D& v, Variable3D& w, Variable3D& p) {
                const LocationType locs[6] = {LocationType::XNegative,
                                              LocationType::XPositive,
                                              LocationType::YNegative,
                                              LocationType::YPositive,
                                              LocationType::ZNegative,
                                              LocationType::ZPositive};
                for (auto* d : geo.domains)
                {
                    for (auto loc : locs)
                    {
                        if (geo.adjacency.count(d) && geo.adjacency[d].count(loc))
                            continue;
                        // Normal velocity = 0 (impermeable), tangential velocities = Neumann (free slip),
                        // pressure = Neumann except one Dirichlet outlet? Use all-Neumann p with normalization.
                        if (loc == LocationType::XNegative || loc == LocationType::XPositive)
                        {
                            set_const_dirichlet_3d(u, d, loc, 0.0);
                            set_neumann_zero_3d(v, d, loc);
                            set_neumann_zero_3d(w, d, loc);
                        }
                        else if (loc == LocationType::YNegative || loc == LocationType::YPositive)
                        {
                            set_neumann_zero_3d(u, d, loc);
                            set_const_dirichlet_3d(v, d, loc, 0.0);
                            set_neumann_zero_3d(w, d, loc);
                        }
                        else
                        {
                            set_neumann_zero_3d(u, d, loc);
                            set_neumann_zero_3d(v, d, loc);
                            set_const_dirichlet_3d(w, d, loc, 0.0);
                        }
                        set_neumann_zero_3d(p, d, loc);
                    }
                }
            };

            // 1-domain reference
            Geometry3D      g1;
            Domain3DUniform S(nx, ny, nz, nx * h, ny * h, nz * h, "S");
            g1.add_domain(&S);
            g1.set_global_spatial_step(h, h, h);
            g1.axis(&S, LocationType::XNegative);
            g1.axis(&S, LocationType::YNegative);
            g1.axis(&S, LocationType::ZNegative);

            Variable3D u1("u1"), v1("v1"), w1("w1"), p1("p1");
            u1.set_geometry(g1);
            v1.set_geometry(g1);
            w1.set_geometry(g1);
            p1.set_geometry(g1);
            field3 uS, vS, wS, pS;
            u1.set_x_face_center_field(&S, uS);
            v1.set_y_face_center_field(&S, vS);
            w1.set_z_face_center_field(&S, wS);
            p1.set_center_field(&S, pS);
            set_free_slip_box(g1, u1, v1, w1, p1);
            init_vel(u1, v1, w1, &S);

            ConcatPoissonSolver3D ps1(&p1);
            ps1.set_parameter(20, 1e-12, 100);
            ConcatNSSolver3D ns1(&u1, &v1, &w1, &p1, &ps1);
            for (int step = 0; step < 5; ++step)
                ns1.solve();

            // 2-domain split along `axis`
            Geometry3D      g2;
            Domain3DUniform A(n, n, n, 1.0, 1.0, 1.0, "A");
            Domain3DUniform B(n, n, n, 1.0, 1.0, 1.0, "B");
            const LocationType pos_loc = (axis == 0) ? LocationType::XPositive
                                                     : (axis == 1 ? LocationType::YPositive : LocationType::ZPositive);
            g2.connect(&A, pos_loc, &B);
            g2.set_global_spatial_step(h, h, h);
            g2.axis(&A, LocationType::XNegative);
            g2.axis(&A, LocationType::YNegative);
            g2.axis(&A, LocationType::ZNegative);

            Variable3D u2("u2"), v2("v2"), w2("w2"), p2("p2");
            u2.set_geometry(g2);
            v2.set_geometry(g2);
            w2.set_geometry(g2);
            p2.set_geometry(g2);
            field3 uA, uB, vA, vB, wA, wB, pA, pB;
            u2.set_x_face_center_field(&A, uA);
            u2.set_x_face_center_field(&B, uB);
            v2.set_y_face_center_field(&A, vA);
            v2.set_y_face_center_field(&B, vB);
            w2.set_z_face_center_field(&A, wA);
            w2.set_z_face_center_field(&B, wB);
            p2.set_center_field(&A, pA);
            p2.set_center_field(&B, pB);
            set_free_slip_box(g2, u2, v2, w2, p2);
            init_vel(u2, v2, w2, &A);
            init_vel(u2, v2, w2, &B);

            ConcatPoissonSolver3D ps2(&p2);
            ps2.set_parameter(20, 1e-12, 100);
            ConcatNSSolver3D ns2(&u2, &v2, &w2, &p2, &ps2);
            for (int step = 0; step < 5; ++step)
                ns2.solve();

            // Verify flat-wall shared corner-edge lines on A (the negative-side block)
            // match B's adjacent physical face buffers (part of Variable3D post-solve contract).
            double flat_corner_err = 0.0;
            if (axis == 0)
            {
                for (int k = 0; k < n; ++k)
                    flat_corner_err = std::max(
                        flat_corner_err, std::abs(u2.corner_z_map[&A][k] - (*u2.buffer_map[&B][LocationType::YNegative])(0, k)));
                for (int j = 0; j < n; ++j)
                    flat_corner_err = std::max(
                        flat_corner_err, std::abs(u2.corner_y_map[&A][j] - (*u2.buffer_map[&B][LocationType::ZNegative])(0, j)));
            }
            else if (axis == 1)
            {
                for (int k = 0; k < n; ++k)
                    flat_corner_err = std::max(
                        flat_corner_err, std::abs(v2.corner_z_map[&A][k] - (*v2.buffer_map[&B][LocationType::XNegative])(0, k)));
                for (int i = 0; i < n; ++i)
                    flat_corner_err = std::max(
                        flat_corner_err, std::abs(v2.corner_x_map[&A][i] - (*v2.buffer_map[&B][LocationType::ZNegative])(i, 0)));
            }
            else
            {
                for (int j = 0; j < n; ++j)
                    flat_corner_err = std::max(
                        flat_corner_err, std::abs(w2.corner_y_map[&A][j] - (*w2.buffer_map[&B][LocationType::XNegative])(j, 0)));
                for (int i = 0; i < n; ++i)
                    flat_corner_err = std::max(
                        flat_corner_err, std::abs(w2.corner_x_map[&A][i] - (*w2.buffer_map[&B][LocationType::YNegative])(i, 0)));
            }

            double max_err = flat_corner_err;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < n; ++k)
                    {
                        max_err = std::max(max_err, std::abs(uA(i, j, k) - uS(i, j, k)));
                        max_err = std::max(max_err, std::abs(vA(i, j, k) - vS(i, j, k)));
                        max_err = std::max(max_err, std::abs(wA(i, j, k) - wS(i, j, k)));
                        const int bi = i + (axis == 0 ? n : 0);
                        const int bj = j + (axis == 1 ? n : 0);
                        const int bk = k + (axis == 2 ? n : 0);
                        max_err      = std::max(max_err, std::abs(uB(i, j, k) - uS(bi, bj, bk)));
                        max_err      = std::max(max_err, std::abs(vB(i, j, k) - vS(bi, bj, bk)));
                        max_err      = std::max(max_err, std::abs(wB(i, j, k) - wS(bi, bj, bk)));
                    }
            return max_err;
        };

        check_le("S3b: 5-step 3D 1-dom vs X-split max|du,dv,dw|", compare_1d_vs_2d_split(0), 1.0e-10);
        check_le("S3b: 5-step 3D 1-dom vs Y-split max|du,dv,dw|", compare_1d_vs_2d_split(1), 1.0e-10);
        check_le("S3b: 5-step 3D 1-dom vs Z-split max|du,dv,dw|", compare_1d_vs_2d_split(2), 1.0e-10);
    }

    // -------------------------------------------------------------------------
    // Slice 4: Seam 2 — ConcatNSSolver3D::phys_boundary_update()
    //   S4a: Deterministic face order (XNeg/YNeg/ZNeg direct face writes happen
    //        before orthogonal mirror/copy buffer fills regardless of map order).
    //   S4b: Physical outer-corner edge closures for all 6 corner_*_map lines
    //        under both Dirichlet and Neumann orthogonal walls.
    // -------------------------------------------------------------------------
    void run_slice_4_ns3d_phys_order_and_outer_edges()
    {
        std::cout << "\n=== Slice 4: ConcatNSSolver3D Phys BC Order & Outer Corner Edges ===" << std::endl;

        TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
        PhysicsConfig&       phys_cfg = PhysicsConfig::Get();
        time_cfg.dt                   = 1.0e-3;
        time_cfg.num_iterations       = 1;
        time_cfg.corr_iter            = 1;
        phys_cfg.set_nu(0.05);

        auto run_single_box = [](bool dirichlet_walls, bool reverse_bc_insert, double& order_err, double& outer_err) {
            const int    n = 6;
            const double h = 1.0 / n;

            Geometry3D      geo;
            Domain3DUniform D(n, n, n, 1.0, 1.0, 1.0, "D");
            geo.add_domain(&D);
            geo.set_global_spatial_step(h, h, h);
            geo.axis(&D, LocationType::XNegative);
            geo.axis(&D, LocationType::YNegative);
            geo.axis(&D, LocationType::ZNegative);

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);
            field3 uD, vD, wD, pD;
            u.set_x_face_center_field(&D, uD);
            v.set_y_face_center_field(&D, vD);
            w.set_z_face_center_field(&D, wD);
            p.set_center_field(&D, pD);

            auto set_orth = [&](Variable3D& var, LocationType loc) {
                if (dirichlet_walls)
                    set_const_dirichlet_3d(var, &D, loc, 0.0);
                else
                    set_neumann_zero_3d(var, &D, loc);
            };

            const LocationType orth_u[4] = {
                LocationType::YNegative, LocationType::YPositive, LocationType::ZNegative, LocationType::ZPositive};
            const LocationType orth_v[4] = {
                LocationType::XNegative, LocationType::XPositive, LocationType::ZNegative, LocationType::ZPositive};
            const LocationType orth_w[4] = {
                LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};

            if (!reverse_bc_insert)
            {
                set_const_dirichlet_3d(u, &D, LocationType::XNegative, 1.0);
                set_const_dirichlet_3d(u, &D, LocationType::XPositive, 1.0);
                for (auto loc : orth_u)
                    set_orth(u, loc);

                set_const_dirichlet_3d(v, &D, LocationType::YNegative, 1.0);
                set_const_dirichlet_3d(v, &D, LocationType::YPositive, 1.0);
                for (auto loc : orth_v)
                    set_orth(v, loc);

                set_const_dirichlet_3d(w, &D, LocationType::ZNegative, 1.0);
                set_const_dirichlet_3d(w, &D, LocationType::ZPositive, 1.0);
                for (auto loc : orth_w)
                    set_orth(w, loc);
            }
            else
            {
                for (auto loc : orth_u)
                    set_orth(u, loc);
                set_const_dirichlet_3d(u, &D, LocationType::XPositive, 1.0);
                set_const_dirichlet_3d(u, &D, LocationType::XNegative, 1.0);

                for (auto loc : orth_v)
                    set_orth(v, loc);
                set_const_dirichlet_3d(v, &D, LocationType::YPositive, 1.0);
                set_const_dirichlet_3d(v, &D, LocationType::YNegative, 1.0);

                for (auto loc : orth_w)
                    set_orth(w, loc);
                set_const_dirichlet_3d(w, &D, LocationType::ZPositive, 1.0);
                set_const_dirichlet_3d(w, &D, LocationType::ZNegative, 1.0);
            }

            const LocationType all_locs[6] = {LocationType::XNegative,
                                              LocationType::XPositive,
                                              LocationType::YNegative,
                                              LocationType::YPositive,
                                              LocationType::ZNegative,
                                              LocationType::ZPositive};
            for (auto loc : all_locs)
                set_neumann_zero_3d(p, &D, loc);

            // Start with zero interior fields so stale pre-assignment reads produce 0 instead of +/-1.
            uD.clear(0.0);
            vD.clear(0.0);
            wD.clear(0.0);

            ConcatPoissonSolver3D ps(&p);
            ConcatNSSolver3D      ns(&u, &v, &w, &p, &ps);

            const double expected = dirichlet_walls ? -1.0 : 1.0;
            order_err             = 0.0;
            for (int k = 0; k < n; ++k)
            {
                order_err = std::max(order_err, std::abs((*u.buffer_map[&D][LocationType::YNegative])(0, k) - expected));
                order_err = std::max(order_err, std::abs((*u.buffer_map[&D][LocationType::YPositive])(0, k) - expected));
                order_err = std::max(order_err, std::abs((*v.buffer_map[&D][LocationType::XNegative])(0, k) - expected));
                order_err = std::max(order_err, std::abs((*v.buffer_map[&D][LocationType::XPositive])(0, k) - expected));
            }
            for (int j = 0; j < n; ++j)
            {
                order_err = std::max(order_err, std::abs((*u.buffer_map[&D][LocationType::ZNegative])(0, j) - expected));
                order_err = std::max(order_err, std::abs((*u.buffer_map[&D][LocationType::ZPositive])(0, j) - expected));
                order_err = std::max(order_err, std::abs((*w.buffer_map[&D][LocationType::XNegative])(j, 0) - expected));
                order_err = std::max(order_err, std::abs((*w.buffer_map[&D][LocationType::XPositive])(j, 0) - expected));
            }
            for (int i = 0; i < n; ++i)
            {
                order_err = std::max(order_err, std::abs((*v.buffer_map[&D][LocationType::ZNegative])(i, 0) - expected));
                order_err = std::max(order_err, std::abs((*v.buffer_map[&D][LocationType::ZPositive])(i, 0) - expected));
                order_err = std::max(order_err, std::abs((*w.buffer_map[&D][LocationType::YNegative])(i, 0) - expected));
                order_err = std::max(order_err, std::abs((*w.buffer_map[&D][LocationType::YPositive])(i, 0) - expected));
            }

            outer_err = 0.0;
            for (int i = 0; i < n; ++i)
            {
                outer_err = std::max(outer_err, std::abs(u.corner_z_map[&D][i] - expected));
                outer_err = std::max(outer_err, std::abs(u.corner_y_map[&D][i] - expected));
                outer_err = std::max(outer_err, std::abs(v.corner_z_map[&D][i] - expected));
                outer_err = std::max(outer_err, std::abs(v.corner_x_map[&D][i] - expected));
                outer_err = std::max(outer_err, std::abs(w.corner_y_map[&D][i] - expected));
                outer_err = std::max(outer_err, std::abs(w.corner_x_map[&D][i] - expected));
            }
        };

        double ord_d_fwd = 0.0, out_d_fwd = 0.0;
        double ord_d_rev = 0.0, out_d_rev = 0.0;
        double ord_n_rev = 0.0, out_n_rev = 0.0;
        run_single_box(true, false, ord_d_fwd, out_d_fwd);
        run_single_box(true, true, ord_d_rev, out_d_rev);
        run_single_box(false, true, ord_n_rev, out_n_rev);

        check_le("S4a: 3D phys_boundary_update order (Dirichlet, fwd)", ord_d_fwd, 1.0e-14);
        check_le("S4a: 3D phys_boundary_update order (Dirichlet, rev)", ord_d_rev, 1.0e-14);
        check_le("S4a: 3D phys_boundary_update order (Neumann, rev)", ord_n_rev, 1.0e-14);
        check_le("S4b: 3D 6 physical outer corner edges (Dirichlet)", out_d_fwd, 1.0e-14);
        check_le("S4b: 3D 6 physical outer corner edges (Neumann)", out_n_rev, 1.0e-14);
    }

    // -------------------------------------------------------------------------
    // Slice 5: Seam 2 — ConcatNSSolver3D::solve() with corr_iter = 2
    // Catches stale u/v/w buffers between consecutive pressure-correction
    // iterations on multi-domain seams and Neumann outlets.
    // -------------------------------------------------------------------------
    void run_slice_5_ns3d_corr_iter_2()
    {
        std::cout << "\n=== Slice 5: ConcatNSSolver3D corr_iter=2 Multi-Iteration Projection ===" << std::endl;

        TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
        PhysicsConfig&       phys_cfg = PhysicsConfig::Get();
        time_cfg.dt                   = 2.0e-3;
        time_cfg.num_iterations       = 1;
        time_cfg.corr_iter            = 2;
        phys_cfg.set_nu(0.05);

        auto compare_corr2 = [](int axis) {
            const int    n  = 6;
            const double h  = 1.0 / n;
            const int    nx = (axis == 0) ? 2 * n : n;
            const int    ny = (axis == 1) ? 2 * n : n;
            const int    nz = (axis == 2) ? 2 * n : n;

            auto init_vel = [h](Variable3D& u, Variable3D& v, Variable3D& w, Domain3DUniform* d) {
                const double ox = d->get_offset_x();
                const double oy = d->get_offset_y();
                const double oz = d->get_offset_z();
                field3&      uf = *u.field_map[d];
                field3&      vf = *v.field_map[d];
                field3&      wf = *w.field_map[d];
                for (int i = 0; i < d->get_nx(); ++i)
                    for (int j = 0; j < d->get_ny(); ++j)
                        for (int k = 0; k < d->get_nz(); ++k)
                        {
                            const double xu = ox + i * h, xc = ox + (i + 0.5) * h;
                            const double yv = oy + j * h, yc = oy + (j + 0.5) * h;
                            const double zw = oz + k * h, zc = oz + (k + 0.5) * h;
                            uf(i, j, k) = 0.4 * std::sin(pi * xu) * std::cos(pi * yc) + 0.3 * std::sin(pi * zc);
                            vf(i, j, k) = -0.3 * std::cos(pi * xc) * std::sin(pi * yv) + 0.2 * std::cos(pi * zc);
                            wf(i, j, k) = 0.5 * std::cos(pi * xc) * std::sin(pi * yc) + 0.25 * std::sin(pi * zw);
                        }
            };

            auto setup_channel_bc = [](Geometry3D& geo, Variable3D& u, Variable3D& v, Variable3D& w, Variable3D& p) {
                const LocationType locs[6] = {LocationType::XNegative,
                                              LocationType::XPositive,
                                              LocationType::YNegative,
                                              LocationType::YPositive,
                                              LocationType::ZNegative,
                                              LocationType::ZPositive};
                for (auto* d : geo.domains)
                {
                    for (auto loc : locs)
                    {
                        if (geo.adjacency.count(d) && geo.adjacency[d].count(loc))
                            continue;
                        set_const_dirichlet_3d(u, d, loc, 0.0);
                        set_const_dirichlet_3d(v, d, loc, 0.0);
                        set_const_dirichlet_3d(w, d, loc, 0.0);
                        set_neumann_zero_3d(p, d, loc);
                    }
                }
            };

            Geometry3D      g1;
            Domain3DUniform S(nx, ny, nz, nx * h, ny * h, nz * h, "S");
            g1.add_domain(&S);
            g1.set_global_spatial_step(h, h, h);
            g1.axis(&S, LocationType::XNegative);
            g1.axis(&S, LocationType::YNegative);
            g1.axis(&S, LocationType::ZNegative);

            Variable3D u1("u1"), v1("v1"), w1("w1"), p1("p1");
            u1.set_geometry(g1);
            v1.set_geometry(g1);
            w1.set_geometry(g1);
            p1.set_geometry(g1);
            field3 uS, vS, wS, pS;
            u1.set_x_face_center_field(&S, uS);
            v1.set_y_face_center_field(&S, vS);
            w1.set_z_face_center_field(&S, wS);
            p1.set_center_field(&S, pS);
            setup_channel_bc(g1, u1, v1, w1, p1);
            init_vel(u1, v1, w1, &S);

            ConcatPoissonSolver3D ps1(&p1);
            ps1.set_parameter(20, 1e-12, 100);
            ConcatNSSolver3D ns1(&u1, &v1, &w1, &p1, &ps1);
            for (int step = 0; step < 5; ++step)
                ns1.solve();

            Geometry3D      g2;
            Domain3DUniform A(n, n, n, 1.0, 1.0, 1.0, "A");
            Domain3DUniform B(n, n, n, 1.0, 1.0, 1.0, "B");
            const LocationType pos_loc = (axis == 0) ? LocationType::XPositive
                                                     : (axis == 1 ? LocationType::YPositive : LocationType::ZPositive);
            g2.connect(&A, pos_loc, &B);
            g2.set_global_spatial_step(h, h, h);
            g2.axis(&A, LocationType::XNegative);
            g2.axis(&A, LocationType::YNegative);
            g2.axis(&A, LocationType::ZNegative);

            Variable3D u2("u2"), v2("v2"), w2("w2"), p2("p2");
            u2.set_geometry(g2);
            v2.set_geometry(g2);
            w2.set_geometry(g2);
            p2.set_geometry(g2);
            field3 uA, uB, vA, vB, wA, wB, pA, pB;
            u2.set_x_face_center_field(&A, uA);
            u2.set_x_face_center_field(&B, uB);
            v2.set_y_face_center_field(&A, vA);
            v2.set_y_face_center_field(&B, vB);
            w2.set_z_face_center_field(&A, wA);
            w2.set_z_face_center_field(&B, wB);
            p2.set_center_field(&A, pA);
            p2.set_center_field(&B, pB);
            setup_channel_bc(g2, u2, v2, w2, p2);
            init_vel(u2, v2, w2, &A);
            init_vel(u2, v2, w2, &B);

            ConcatPoissonSolver3D ps2(&p2);
            ps2.set_parameter(20, 1e-12, 100);
            ConcatNSSolver3D ns2(&u2, &v2, &w2, &p2, &ps2);
            for (int step = 0; step < 5; ++step)
                ns2.solve();

            double max_err = 0.0;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < n; ++k)
                    {
                        max_err = std::max(max_err, std::abs(uA(i, j, k) - uS(i, j, k)));
                        max_err = std::max(max_err, std::abs(vA(i, j, k) - vS(i, j, k)));
                        max_err = std::max(max_err, std::abs(wA(i, j, k) - wS(i, j, k)));
                        const int bi = i + (axis == 0 ? n : 0);
                        const int bj = j + (axis == 1 ? n : 0);
                        const int bk = k + (axis == 2 ? n : 0);
                        max_err      = std::max(max_err, std::abs(uB(i, j, k) - uS(bi, bj, bk)));
                        max_err      = std::max(max_err, std::abs(vB(i, j, k) - vS(bi, bj, bk)));
                        max_err      = std::max(max_err, std::abs(wB(i, j, k) - wS(bi, bj, bk)));
                    }
            return max_err;
        };

        check_le("S5a: 5-step corr_iter=2 3D X-split max|du,dv,dw|", compare_corr2(0), 1.0e-10);
        check_le("S5b: 5-step corr_iter=2 3D Z-split max|du,dv,dw|", compare_corr2(2), 1.0e-10);
        time_cfg.corr_iter = 1;
    }

    // -------------------------------------------------------------------------
    // Slice 6: Seam 3 — PhysicalPESolver3D on Y-Z plane T-junction (D-C-L-R)
    // Catches:
    //   1) physical_pe_solver3d_boundary.cpp#L788 wrong (0, diag_nz-1) index
    //      for w_var->corner_x_map[D] (causes O(1/h) diverging dw/dy at D's corner!)
    //   2) single-pass nondiag_shared_boundary_update() stale corner read when R
    //      precedes C in geo.domains
    //   3) phys_boundary_update() unordered_map iteration order dependence.
    // -------------------------------------------------------------------------
    void run_slice_6_physical_pe3d_yz_diag()
    {
        std::cout << "\n=== Slice 6: PhysicalPESolver3D Y-Z T-Junction MMS & Order ===" << std::endl;

        auto calc_u = [](double x, double y, double z) {
            return std::sin(0.7 * x + 0.3) * std::cos(0.9 * y + 0.2) * std::sin(0.8 * z + 0.4);
        };
        auto calc_v = [](double x, double y, double z) {
            return std::cos(0.6 * x + 0.1) * std::sin(1.1 * y + 0.5) * std::cos(0.7 * z + 0.2);
        };
        auto calc_w = [](double x, double y, double z) {
            // sin(pi*y) has w_yy == 0 on integer walls y=1,2 so wall mirror is O(h^3)
            // while +0.6*y - 0.5*z breaks (y,z) symmetry strongly across L(i,ny-1,0) vs L(i,0,nz-1).
            return 1.0 + 0.8 * std::cos(0.5 * x + 0.2) * std::sin(pi * y) * std::cos(1.1 * z + 0.3) + 0.6 * y -
                   0.5 * z;
        };
        auto calc_dwdy = [](double x, double y, double z) {
            return 0.8 * pi * std::cos(0.5 * x + 0.2) * std::cos(pi * y) * std::cos(1.1 * z + 0.3) + 0.6;
        };

        auto eval_yz_t = [&](int rank, bool reverse_order, double& dwdy_D_max_err, double& rhs_D_corner_val,
                             double& rhs_R_corner_val) {
            const double h = 1.0 / rank;

            Geometry3D      geo;
            Domain3DUniform C(rank, rank, rank, 1.0, 1.0, 1.0, "C");
            Domain3DUniform L(rank, rank, rank, 1.0, 1.0, 1.0, "L"); // YNegative of C
            Domain3DUniform R(rank, rank, rank, 1.0, 1.0, 1.0, "R"); // YPositive of C
            Domain3DUniform D(rank, rank, rank, 1.0, 1.0, 1.0, "D"); // ZNegative of C
            Domain3DUniform U(rank, rank, rank, 1.0, 1.0, 1.0, "U"); // ZPositive of C

            if (!reverse_order)
            {
                geo.connect(&C, LocationType::YNegative, &L);
                geo.connect(&C, LocationType::YPositive, &R);
                geo.connect(&C, LocationType::ZNegative, &D);
                geo.connect(&C, LocationType::ZPositive, &U);
            }
            else
            {
                geo.connect(&R, LocationType::YNegative, &C);
                geo.connect(&U, LocationType::ZNegative, &C);
                geo.connect(&D, LocationType::ZPositive, &C);
                geo.connect(&L, LocationType::YPositive, &C);
            }
            geo.set_global_spatial_step(h, h, h);
            geo.axis(&L, LocationType::YNegative);
            geo.axis(&D, LocationType::ZNegative);
            geo.axis(&C, LocationType::XNegative);

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);

            field3 uC, uL, uR, uD, uU, vC, vL, vR, vD, vU, wC, wL, wR, wD, wU, pC, pL, pR, pD, pU;
            u.set_x_face_center_field(&C, uC);
            u.set_x_face_center_field(&L, uL);
            u.set_x_face_center_field(&R, uR);
            u.set_x_face_center_field(&D, uD);
            u.set_x_face_center_field(&U, uU);
            v.set_y_face_center_field(&C, vC);
            v.set_y_face_center_field(&L, vL);
            v.set_y_face_center_field(&R, vR);
            v.set_y_face_center_field(&D, vD);
            v.set_y_face_center_field(&U, vU);
            w.set_z_face_center_field(&C, wC);
            w.set_z_face_center_field(&L, wL);
            w.set_z_face_center_field(&R, wR);
            w.set_z_face_center_field(&D, wD);
            w.set_z_face_center_field(&U, wU);
            p.set_center_field(&C, pC);
            p.set_center_field(&L, pL);
            p.set_center_field(&R, pR);
            p.set_center_field(&D, pD);
            p.set_center_field(&U, pU);

            u.set_boundary_type(PDEBoundaryType::Dirichlet);
            u.set_boundary(calc_u);
            u.set_value(calc_u);

            v.set_boundary_type(PDEBoundaryType::Dirichlet);
            v.set_boundary(calc_v);
            v.set_value(calc_v);

            w.set_boundary_type(PDEBoundaryType::Dirichlet);
            w.set_boundary(calc_w);
            w.set_value(calc_w);

            p.set_boundary_type(PDEBoundaryType::Neumann);
            p.set_buffer([](double, double, double) { return 0.0; });

            ConcatPoissonSolver3D p_solver(&p);
            PhysicalPESolver3D    ppe(&u, &v, &w, &p, &p_solver, 1.0);

            // Populate boundaries strictly through the PhysicalPESolver3D boundary pipeline
            // (starting from zeroed buffers/corners, as in a fresh post-solve call).
            ppe.phys_boundary_update();
            ppe.nondiag_shared_boundary_update();
            ppe.diag_shared_boundary_update();
            ppe.calc_rhs();

            // Check max|dw/dy - exact| on D (including the corner edge j=0, k=rank-1
            // that depends on w.corner_x_map[D]).
            dwdy_D_max_err = 0.0;
            field3& dwdy_D = *ppe.dwdy_map.at(&D);
            for (int i = 0; i < rank; ++i)
                for (int j = 0; j < rank; ++j)
                    for (int k = 0; k < rank; ++k)
                    {
                        const double x = D.get_offset_x() + (i + 0.5) * h;
                        const double y = D.get_offset_y() + (j + 0.5) * h;
                        const double z = D.get_offset_z() + (k + 0.5) * h;
                        dwdy_D_max_err = std::max(dwdy_D_max_err, std::abs(dwdy_D(i, j, k) - calc_dwdy(x, y, z)));
                    }

            rhs_D_corner_val = pD(rank / 2, 0, rank - 1);
            rhs_R_corner_val = pR(rank / 2, 0, rank - 1);
        };

        double err8_fwd = 0.0, rhsD8_fwd = 0.0, rhsR8_fwd = 0.0;
        double err8_rev = 0.0, rhsD8_rev = 0.0, rhsR8_rev = 0.0;
        double err16_fwd = 0.0, rhsD16_fwd = 0.0, rhsR16_fwd = 0.0;
        eval_yz_t(8, false, err8_fwd, rhsD8_fwd, rhsR8_fwd);
        eval_yz_t(8, true, err8_rev, rhsD8_rev, rhsR8_rev);
        eval_yz_t(16, false, err16_fwd, rhsD16_fwd, rhsR16_fwd);

        const double order_dwdy = std::log2(err8_fwd / err16_fwd);
        check_le("S6a: PhysicalPE3D Y-Z dw/dy max err on D (rank=16)", err16_fwd, 2.0e-2);
        check_in_range("S6a: PhysicalPE3D Y-Z dw/dy 2nd-order (8->16)", order_dwdy, 1.80, 2.20);
        check_le("S6b: PhysicalPE3D Y-Z domain-order inv (D corner)", std::abs(rhsD8_fwd - rhsD8_rev), 1.0e-12);
        check_le("S6b: PhysicalPE3D Y-Z domain-order inv (R corner)", std::abs(rhsR8_fwd - rhsR8_rev), 1.0e-12);
    }

    // -------------------------------------------------------------------------
    // Slice 7: Variable3D::set_corner() must include domain offsets (offset_x/y/z)
    //          when evaluating corner_x_map / corner_y_map / corner_z_map.
    // -------------------------------------------------------------------------
    void run_slice_7_variable3d_set_corner_offset()
    {
        std::cout << "\n=== Slice 7: Variable3D::set_corner() Non-Zero Domain Offsets ===" << std::endl;

        const int    nx = 4, ny = 5, nz = 6;
        const double hx = 0.25, hy = 0.2, hz = 0.5;

        Geometry3D      geo;
        Domain3DUniform D(nx, ny, nz, nx * hx, ny * hy, nz * hz, "D");
        geo.add_domain(&D);
        geo.axis(&D, LocationType::XNegative);
        geo.axis(&D, LocationType::YNegative);
        geo.axis(&D, LocationType::ZNegative);
        geo.global_move_x(1.5);
        geo.global_move_y(-2.25);
        geo.global_move_z(3.75);

        Variable3D u("u"), v("v"), w("w");
        u.set_geometry(geo);
        v.set_geometry(geo);
        w.set_geometry(geo);
        field3 uD, vD, wD;
        u.set_x_face_center_field(&D, uD);
        v.set_y_face_center_field(&D, vD);
        w.set_z_face_center_field(&D, wD);

        auto linear_fn = [](double x, double y, double z) { return 2.3 * x - 1.7 * y + 0.9 * z + 0.4; };
        u.set_corner(linear_fn);
        v.set_corner(linear_fn);
        w.set_corner(linear_fn);

        const double ox = D.get_offset_x();
        const double oy = D.get_offset_y();
        const double oz = D.get_offset_z();

        double max_u_err = 0.0;
        for (int j = 0; j < ny; ++j)
            max_u_err = std::max(
                max_u_err, std::abs(u.corner_y_map[&D][j] - linear_fn(ox + nx * hx, oy + (j + 0.5) * hy, oz - 0.5 * hz)));
        for (int k = 0; k < nz; ++k)
            max_u_err = std::max(
                max_u_err, std::abs(u.corner_z_map[&D][k] - linear_fn(ox + nx * hx, oy - 0.5 * hy, oz + (k + 0.5) * hz)));

        double max_v_err = 0.0;
        for (int i = 0; i < nx; ++i)
            max_v_err = std::max(
                max_v_err, std::abs(v.corner_x_map[&D][i] - linear_fn(ox + (i + 0.5) * hx, oy + ny * hy, oz - 0.5 * hz)));
        for (int k = 0; k < nz; ++k)
            max_v_err = std::max(
                max_v_err, std::abs(v.corner_z_map[&D][k] - linear_fn(ox - 0.5 * hx, oy + ny * hy, oz + (k + 0.5) * hz)));

        double max_w_err = 0.0;
        for (int i = 0; i < nx; ++i)
            max_w_err = std::max(
                max_w_err, std::abs(w.corner_x_map[&D][i] - linear_fn(ox + (i + 0.5) * hx, oy - 0.5 * hy, oz + nz * hz)));
        for (int j = 0; j < ny; ++j)
            max_w_err = std::max(
                max_w_err, std::abs(w.corner_y_map[&D][j] - linear_fn(ox - 0.5 * hx, oy + (j + 0.5) * hy, oz + nz * hz)));

        check_le("S7: Variable3D::set_corner XFace offset accuracy", max_u_err, 1.0e-12);
        check_le("S7: Variable3D::set_corner YFace offset accuracy", max_v_err, 1.0e-12);
        check_le("S7: Variable3D::set_corner ZFace offset accuracy", max_w_err, 1.0e-12);
    }
} // namespace

int main()
{
    EnvironmentConfig& env_cfg = EnvironmentConfig::Get();
    env_cfg.showGmresRes       = false;
    env_cfg.showCurrentStep    = false;

    run_slice_1_poisson3d_periodic_singular();
    run_slice_2_chasing_precompute();
    run_slice_3_ns3d_shared_edges();
    run_slice_4_ns3d_phys_order_and_outer_edges();
    run_slice_5_ns3d_corr_iter_2();
    run_slice_6_physical_pe3d_yz_diag();
    run_slice_7_variable3d_set_corner_offset();

    std::cout << "\n============================================================" << std::endl;
    std::cout << "Summary: " << (g_total_checks - g_failed_checks) << "/" << g_total_checks << " checks "
              << (g_failed_checks == 0 ? "PASSED" : "FAILED") << std::endl;
    std::cout << "============================================================" << std::endl;
    return g_failed_checks == 0 ? 0 : 1;
}
