#include "base/config.h"
#include "base/domain/domain3d.h"
#include "base/domain/geometry3d.h"
#include "base/domain/variable3d.h"
#include "base/field/field2.h"
#include "base/field/field3.h"
#include "base/location_boundary.h"
#include "ns/boundary_3d_utils.h"
#include "ns/ns_solver3d.h"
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

    double smooth_p3(double x, double y, double z)
    {
        return std::sin(1.4 * x + 0.2) * std::cos(1.8 * y - 0.15) * std::cos(2.1 * z + 0.3) + 0.2 * x * x -
               0.15 * y * y + 0.1 * z * z + 0.25 * x * z;
    }

    std::unordered_map<Domain3DUniform*, field3>
    eval_fv_laplacian_3d(const Geometry3D&                                   geo,
                         const Variable3D&                                   p_var,
                         const std::unordered_map<Domain3DUniform*, field3>& p_fields)
    {
        std::unordered_map<Domain3DUniform*, field3> lap;
        for (auto* dom : geo.domains)
        {
            const int    nx = dom->get_nx();
            const int    ny = dom->get_ny();
            const int    nz = dom->get_nz();
            const double hx = dom->get_hx();
            const double hy = dom->get_hy();
            const double hz = dom->get_hz();

            const field3& p = p_fields.at(dom);
            field3        out(nx, ny, nz);

            const auto& types = p_var.boundary_type_map.at(dom);
            const auto& bufs  = p_var.buffer_map.at(dom);

            auto adj_dom = [&](LocationType loc) -> Domain3DUniform* {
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
            const auto tzneg = types.at(LocationType::ZNegative);
            const auto tzpos = types.at(LocationType::ZPositive);

            Domain3DUniform* d_xneg = adj_dom(LocationType::XNegative);
            Domain3DUniform* d_xpos = adj_dom(LocationType::XPositive);
            Domain3DUniform* d_yneg = adj_dom(LocationType::YNegative);
            Domain3DUniform* d_ypos = adj_dom(LocationType::YPositive);
            Domain3DUniform* d_zneg = adj_dom(LocationType::ZNegative);
            Domain3DUniform* d_zpos = adj_dom(LocationType::ZPositive);

            const field2* bxneg = bufs.count(LocationType::XNegative) ? bufs.at(LocationType::XNegative) : nullptr;
            const field2* bxpos = bufs.count(LocationType::XPositive) ? bufs.at(LocationType::XPositive) : nullptr;
            const field2* byneg = bufs.count(LocationType::YNegative) ? bufs.at(LocationType::YNegative) : nullptr;
            const field2* bypos = bufs.count(LocationType::YPositive) ? bufs.at(LocationType::YPositive) : nullptr;
            const field2* bzneg = bufs.count(LocationType::ZNegative) ? bufs.at(LocationType::ZNegative) : nullptr;
            const field2* bzpos = bufs.count(LocationType::ZPositive) ? bufs.at(LocationType::ZPositive) : nullptr;

            for (int i = 0; i < nx; ++i)
            {
                for (int j = 0; j < ny; ++j)
                {
                    for (int k = 0; k < nz; ++k)
                    {
                        const double pc = p(i, j, k);

                        double fw = 0.0;
                        if (i > 0)
                            fw = (pc - p(i - 1, j, k)) / hx;
                        else if (txneg == PDEBoundaryType::Adjacented)
                            fw = (pc - p_fields.at(d_xneg)(d_xneg->get_nx() - 1, j, k)) / (0.5 * (hx + d_xneg->get_hx()));
                        else if (txneg == PDEBoundaryType::Dirichlet)
                            fw = (pc - (bxneg ? (*bxneg)(j, k) : 0.0)) / hx;
                        else if (txneg == PDEBoundaryType::Neumann)
                            fw = bxneg ? (*bxneg)(j, k) : 0.0;
                        else if (txneg == PDEBoundaryType::Periodic)
                            fw = (pc - p(nx - 1, j, k)) / hx;

                        double fe = 0.0;
                        if (i + 1 < nx)
                            fe = (p(i + 1, j, k) - pc) / hx;
                        else if (txpos == PDEBoundaryType::Adjacented)
                            fe = (p_fields.at(d_xpos)(0, j, k) - pc) / (0.5 * (hx + d_xpos->get_hx()));
                        else if (txpos == PDEBoundaryType::Dirichlet)
                            fe = ((bxpos ? (*bxpos)(j, k) : 0.0) - pc) / hx;
                        else if (txpos == PDEBoundaryType::Neumann)
                            fe = bxpos ? (*bxpos)(j, k) : 0.0;
                        else if (txpos == PDEBoundaryType::Periodic)
                            fe = (p(0, j, k) - pc) / hx;

                        double fs = 0.0;
                        if (j > 0)
                            fs = (pc - p(i, j - 1, k)) / hy;
                        else if (tyneg == PDEBoundaryType::Adjacented)
                            fs = (pc - p_fields.at(d_yneg)(i, d_yneg->get_ny() - 1, k)) / (0.5 * (hy + d_yneg->get_hy()));
                        else if (tyneg == PDEBoundaryType::Dirichlet)
                            fs = (pc - (byneg ? (*byneg)(i, k) : 0.0)) / hy;
                        else if (tyneg == PDEBoundaryType::Neumann)
                            fs = byneg ? (*byneg)(i, k) : 0.0;
                        else if (tyneg == PDEBoundaryType::Periodic)
                            fs = (pc - p(i, ny - 1, k)) / hy;

                        double fn = 0.0;
                        if (j + 1 < ny)
                            fn = (p(i, j + 1, k) - pc) / hy;
                        else if (typos == PDEBoundaryType::Adjacented)
                            fn = (p_fields.at(d_ypos)(i, 0, k) - pc) / (0.5 * (hy + d_ypos->get_hy()));
                        else if (typos == PDEBoundaryType::Dirichlet)
                            fn = ((bypos ? (*bypos)(i, k) : 0.0) - pc) / hy;
                        else if (typos == PDEBoundaryType::Neumann)
                            fn = bypos ? (*bypos)(i, k) : 0.0;
                        else if (typos == PDEBoundaryType::Periodic)
                            fn = (p(i, 0, k) - pc) / hy;

                        double fb = 0.0;
                        if (k > 0)
                            fb = (pc - p(i, j, k - 1)) / hz;
                        else if (tzneg == PDEBoundaryType::Adjacented)
                            fb = (pc - p_fields.at(d_zneg)(i, j, d_zneg->get_nz() - 1)) / (0.5 * (hz + d_zneg->get_hz()));
                        else if (tzneg == PDEBoundaryType::Dirichlet)
                            fb = (pc - (bzneg ? (*bzneg)(i, j) : 0.0)) / hz;
                        else if (tzneg == PDEBoundaryType::Neumann)
                            fb = bzneg ? (*bzneg)(i, j) : 0.0;
                        else if (tzneg == PDEBoundaryType::Periodic)
                            fb = (pc - p(i, j, nz - 1)) / hz;

                        double ft = 0.0;
                        if (k + 1 < nz)
                            ft = (p(i, j, k + 1) - pc) / hz;
                        else if (tzpos == PDEBoundaryType::Adjacented)
                            ft = (p_fields.at(d_zpos)(i, j, 0) - pc) / (0.5 * (hz + d_zpos->get_hz()));
                        else if (tzpos == PDEBoundaryType::Dirichlet)
                            ft = ((bzpos ? (*bzpos)(i, j) : 0.0) - pc) / hz;
                        else if (tzpos == PDEBoundaryType::Neumann)
                            ft = bzpos ? (*bzpos)(i, j) : 0.0;
                        else if (tzpos == PDEBoundaryType::Periodic)
                            ft = (p(i, j, 0) - pc) / hz;

                        out(i, j, k) = (fe - fw) / hx + (fn - fs) / hy + (ft - fb) / hz;
                    }
                }
            }
            lap.emplace(dom, std::move(out));
        }
        return lap;
    }

    double max_diff_3d(const Geometry3D&                                   geo,
                       const std::unordered_map<Domain3DUniform*, field3*>& a,
                       const std::unordered_map<Domain3DUniform*, field3>&  b,
                       bool                                                 remove_vol_mean = false)
    {
        double mean_a = 0.0, mean_b = 0.0;
        if (remove_vol_mean)
        {
            double vol_sum = 0.0;
            for (auto* dom : geo.domains)
            {
                const double vol = dom->get_hx() * dom->get_hy() * dom->get_hz();
                const field3& fa = *a.at(dom);
                const field3& fb = b.at(dom);
                for (int i = 0; i < dom->get_nx(); ++i)
                    for (int j = 0; j < dom->get_ny(); ++j)
                        for (int k = 0; k < dom->get_nz(); ++k)
                        {
                            mean_a += fa(i, j, k) * vol;
                            mean_b += fb(i, j, k) * vol;
                        }
                vol_sum += static_cast<double>(dom->get_nx() * dom->get_ny() * dom->get_nz()) * vol;
            }
            mean_a /= vol_sum;
            mean_b /= vol_sum;
        }

        double err = 0.0;
        for (auto* dom : geo.domains)
        {
            const field3& fa = *a.at(dom);
            const field3& fb = b.at(dom);
            for (int i = 0; i < dom->get_nx(); ++i)
                for (int j = 0; j < dom->get_ny(); ++j)
                    for (int k = 0; k < dom->get_nz(); ++k)
                        err = std::max(err, std::abs((fa(i, j, k) - mean_a) - (fb(i, j, k) - mean_b)));
        }
        return err;
    }

    void setup_exact_3d(const Geometry3D&                             geo,
                        Variable3D&                                   p_var,
                        std::unordered_map<Domain3DUniform*, field3>& exact)
    {
        for (auto* dom : geo.domains)
        {
            const int    nx = dom->get_nx(), ny = dom->get_ny(), nz = dom->get_nz();
            const double hx = dom->get_hx(), hy = dom->get_hy(), hz = dom->get_hz();
            const double ox = dom->get_offset_x(), oy = dom->get_offset_y(), oz = dom->get_offset_z();

            field3 f(nx, ny, nz);
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    for (int k = 0; k < nz; ++k)
                        f(i, j, k) = smooth_p3(ox + (i + 0.5) * hx, oy + (j + 0.5) * hy, oz + (k + 0.5) * hz);
            exact.emplace(dom, std::move(f));

            auto& types = p_var.boundary_type_map.at(dom);
            auto& bufs  = p_var.buffer_map.at(dom);
            if (types[LocationType::XNegative] == PDEBoundaryType::Dirichlet)
                for (int j = 0; j < ny; ++j)
                    for (int k = 0; k < nz; ++k)
                        (*bufs[LocationType::XNegative])(j, k) =
                            smooth_p3(ox - 0.5 * hx, oy + (j + 0.5) * hy, oz + (k + 0.5) * hz);
            if (types[LocationType::XPositive] == PDEBoundaryType::Dirichlet)
                for (int j = 0; j < ny; ++j)
                    for (int k = 0; k < nz; ++k)
                        (*bufs[LocationType::XPositive])(j, k) =
                            smooth_p3(ox + (nx + 0.5) * hx, oy + (j + 0.5) * hy, oz + (k + 0.5) * hz);
            if (types[LocationType::YNegative] == PDEBoundaryType::Dirichlet)
                for (int i = 0; i < nx; ++i)
                    for (int k = 0; k < nz; ++k)
                        (*bufs[LocationType::YNegative])(i, k) =
                            smooth_p3(ox + (i + 0.5) * hx, oy - 0.5 * hy, oz + (k + 0.5) * hz);
            if (types[LocationType::YPositive] == PDEBoundaryType::Dirichlet)
                for (int i = 0; i < nx; ++i)
                    for (int k = 0; k < nz; ++k)
                        (*bufs[LocationType::YPositive])(i, k) =
                            smooth_p3(ox + (i + 0.5) * hx, oy + (ny + 0.5) * hy, oz + (k + 0.5) * hz);
            if (types[LocationType::ZNegative] == PDEBoundaryType::Dirichlet)
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        (*bufs[LocationType::ZNegative])(i, j) =
                            smooth_p3(ox + (i + 0.5) * hx, oy + (j + 0.5) * hy, oz - 0.5 * hz);
            if (types[LocationType::ZPositive] == PDEBoundaryType::Dirichlet)
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        (*bufs[LocationType::ZPositive])(i, j) =
                            smooth_p3(ox + (i + 0.5) * hx, oy + (j + 0.5) * hy, oz + (nz + 0.5) * hz);
        }

        auto rhs = eval_fv_laplacian_3d(geo, p_var, exact);
        for (auto* dom : geo.domains)
            (*p_var.field_map.at(dom)) = rhs.at(dom);
    }

    void test_3d_poisson_seams()
    {
        std::cout << "\n=== 3D Poisson Anisotropic & Unequal-Normal-Step Seams ===" << std::endl;

        auto run_pair = [](const std::string& name,
                           LocationType       dir,
                           int nx1, int ny1, int nz1, double lx1, double ly1, double lz1,
                           int nx2, int ny2, int nz2, double lx2, double ly2, double lz2,
                           bool pure_neumann) {
            Geometry3D      geo;
            Domain3DUniform D1(nx1, ny1, nz1, lx1, ly1, lz1, "D1");
            Domain3DUniform D2(nx2, ny2, nz2, lx2, ly2, lz2, "D2");
            geo.connect(&D1, dir, &D2);
            geo.axis(&D1, LocationType::XNegative);
            geo.axis(&D1, LocationType::YNegative);
            geo.axis(&D1, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            Variable3D p("p");
            p.set_geometry(geo);
            field3 p1, p2;
            p.set_center_field(&D1, p1);
            p.set_center_field(&D2, p2);

            for (auto* dom : geo.domains)
            {
                for (auto loc : kBoundaryLocations3D)
                {
                    if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                        p.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    else
                        p.set_boundary_type(dom, loc, PDEBoundaryType::Neumann);
                }
            }
            if (!pure_neumann)
            {
                p.set_boundary_type(&D1, opposite(dir), PDEBoundaryType::Dirichlet);
                p.set_boundary_type(&D2, dir, PDEBoundaryType::Dirichlet);
            }

            std::unordered_map<Domain3DUniform*, field3> exact;
            setup_exact_3d(geo, p, exact);

            if (pure_neumann)
            {
                for (auto* dom : geo.domains)
                {
                    field3& f = *p.field_map.at(dom);
                    for (int i = 0; i < dom->get_nx(); ++i)
                        for (int j = 0; j < dom->get_ny(); ++j)
                            for (int k = 0; k < dom->get_nz(); ++k)
                                f(i, j, k) += 0.23;
                }
                const double rm = normalizeRhsForNeumannBc(p, geo.domains, p.field_map);
                check_le(name + " vol-weighted Neumann shift", std::abs(rm - 0.23), 1.0e-13);
            }

            ConcatPoissonSolver3D solver(&p);
            solver.set_parameter(40, 1.0e-12, 200);
            solver.solve();

            check_le(name + " exactness", max_diff_3d(geo, p.field_map, exact, pure_neumann), 1.0e-10);
        };

        // 1) Y-seam with hx != hy != hz, hy_1 == hy_2
        run_pair("3D-Y-aniso-eq", LocationType::YPositive, 6, 6, 6, 0.18, 0.06, 0.12, 6, 8, 6, 0.18, 0.08, 0.12, false);
        // 2) Z-seam with hx != hy != hz, hz_1 == hz_2
        run_pair("3D-Z-aniso-eq", LocationType::ZPositive, 6, 6, 6, 0.18, 0.12, 0.06, 6, 6, 8, 0.18, 0.12, 0.08, false);
        // 3) X-seam with hx_1 != hx_2, hy != hz
        run_pair("3D-X-unequal", LocationType::XPositive, 6, 6, 6, 0.06, 0.12, 0.18, 8, 6, 6, 0.16, 0.12, 0.18, false);
        // 4) Y-seam with hy_1 != hy_2
        run_pair("3D-Y-unequal", LocationType::YPositive, 6, 6, 6, 0.18, 0.06, 0.12, 6, 6, 6, 0.18, 0.12, 0.12, false);
        // 5) Z-seam with hz_1 != hz_2
        run_pair("3D-Z-unequal", LocationType::ZPositive, 6, 6, 6, 0.18, 0.12, 0.06, 6, 6, 6, 0.18, 0.12, 0.15, false);
        // 6) Pure-Neumann X-seam with hx_1 != hx_2 (unequal cell volumes)
        run_pair("3D-X-Neumann-unequal", LocationType::XPositive, 6, 6, 6, 0.06, 0.12, 0.18, 6, 6, 6, 0.15, 0.12, 0.18, true);
    }

    void test_3d_ns_projection()
    {
        std::cout << "\n=== 3D NS Projection Across Unequal-Normal-Step Seams ===" << std::endl;

        auto run_ns3d_split = [](const std::string& tag,
                                 LocationType       dir,
                                 int nx1, int ny1, int nz1, double lx1, double ly1, double lz1,
                                 int nx2, int ny2, int nz2, double lx2, double ly2, double lz2) {
            Geometry3D      geo;
            Domain3DUniform D1(nx1, ny1, nz1, lx1, ly1, lz1, "D1");
            Domain3DUniform D2(nx2, ny2, nz2, lx2, ly2, lz2, "D2");
            geo.connect(&D1, dir, &D2);
            geo.axis(&D1, LocationType::XNegative);
            geo.axis(&D1, LocationType::YNegative);
            geo.axis(&D1, LocationType::ZNegative);
            geo.check();
            geo.solve_prepare();

            TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
            PhysicsConfig&       phys_cfg = PhysicsConfig::Get();
            time_cfg.dt                   = 1.0e-3;
            time_cfg.num_iterations       = 3;
            time_cfg.corr_iter            = 1;
            phys_cfg.set_Re(20.0);

            Variable3D u("u"), v("v"), w("w"), p("p");
            u.set_geometry(geo);
            v.set_geometry(geo);
            w.set_geometry(geo);
            p.set_geometry(geo);

            field3 u1, u2, v1, v2, w1, w2, p1, p2;
            u.set_x_face_center_field(&D1, u1);
            u.set_x_face_center_field(&D2, u2);
            v.set_y_face_center_field(&D1, v1);
            v.set_y_face_center_field(&D2, v2);
            w.set_z_face_center_field(&D1, w1);
            w.set_z_face_center_field(&D2, w2);
            p.set_center_field(&D1, p1);
            p.set_center_field(&D2, p2);

            auto set_dir_val = [](Variable3D& var, Domain3DUniform* dom, LocationType loc, double val) {
                var.set_boundary_type(dom, loc, PDEBoundaryType::Dirichlet);
                var.set_boundary_value(dom, loc, val);
                var.has_boundary_value_map[dom][loc] = (val != 0.0);
            };
            auto set_neu_zero = [](Variable3D& var, Domain3DUniform* dom, LocationType loc) {
                var.set_boundary_type(dom, loc, PDEBoundaryType::Neumann);
                var.set_boundary_value(dom, loc, 0.0);
                var.has_boundary_value_map[dom][loc] = false;
            };

            for (auto* dom : geo.domains)
            {
                for (auto loc : kBoundaryLocations3D)
                {
                    if (geo.adjacency.count(dom) && geo.adjacency.at(dom).count(loc))
                    {
                        u.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                        v.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                        w.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                        p.set_boundary_type(dom, loc, PDEBoundaryType::Adjacented);
                    }
                    else
                    {
                        set_dir_val(u, dom, loc, 0.0);
                        set_dir_val(v, dom, loc, 0.0);
                        set_dir_val(w, dom, loc, 0.0);
                        set_neu_zero(p, dom, loc);
                    }
                }
            }

            // Drive flow along the split direction: Dirichlet inlet at D1 opposite(dir), Neumann vel + p=0 at D2 dir
            if (dir == LocationType::XPositive)
                set_dir_val(u, &D1, LocationType::XNegative, 1.0);
            else if (dir == LocationType::YPositive)
                set_dir_val(v, &D1, LocationType::YNegative, 1.0);
            else
                set_dir_val(w, &D1, LocationType::ZNegative, 1.0);

            set_neu_zero(u, &D2, dir);
            set_neu_zero(v, &D2, dir);
            set_neu_zero(w, &D2, dir);
            set_dir_val(p, &D2, dir, 0.0);

            ConcatPoissonSolver3D p_solver(&p);
            p_solver.set_parameter(40, 1.0e-15, 200);
            ConcatNSSolver3D ns(&u, &v, &w, &p, &p_solver);

            for (int step = 0; step < 3; ++step)
                ns.solve();

            double max_div_inner = 0.0;
            double max_div_seam  = 0.0;
            for (auto* dom : geo.domains)
            {
                const field3& uf   = *u.field_map.at(dom);
                const field3& vf   = *v.field_map.at(dom);
                const field3& wf   = *w.field_map.at(dom);
                const field2& uxp  = *u.buffer_map.at(dom).at(LocationType::XPositive);
                const field2& vyp  = *v.buffer_map.at(dom).at(LocationType::YPositive);
                const field2& wzp  = *w.buffer_map.at(dom).at(LocationType::ZPositive);
                const int     nx   = dom->get_nx(), ny = dom->get_ny(), nz = dom->get_nz();
                const double  hx   = dom->get_hx(), hy = dom->get_hy(), hz = dom->get_hz();

                const bool axn = (u.boundary_type_map.at(dom).at(LocationType::XNegative) == PDEBoundaryType::Adjacented);
                const bool axp = (u.boundary_type_map.at(dom).at(LocationType::XPositive) == PDEBoundaryType::Adjacented);
                const bool ayn = (v.boundary_type_map.at(dom).at(LocationType::YNegative) == PDEBoundaryType::Adjacented);
                const bool ayp = (v.boundary_type_map.at(dom).at(LocationType::YPositive) == PDEBoundaryType::Adjacented);
                const bool azn = (w.boundary_type_map.at(dom).at(LocationType::ZNegative) == PDEBoundaryType::Adjacented);
                const bool azp = (w.boundary_type_map.at(dom).at(LocationType::ZPositive) == PDEBoundaryType::Adjacented);

                for (int i = 0; i < nx; ++i)
                {
                    for (int j = 0; j < ny; ++j)
                    {
                        for (int k = 0; k < nz; ++k)
                        {
                            // Skip outlet Neumann-rewritten last layer of D2
                            if (dom == &D2 && ((dir == LocationType::XPositive && i == nx - 1) ||
                                               (dir == LocationType::YPositive && j == ny - 1) ||
                                               (dir == LocationType::ZPositive && k == nz - 1)))
                                continue;
                            const double ur  = (i + 1 < nx) ? uf(i + 1, j, k) : uxp(j, k);
                            const double vt  = (j + 1 < ny) ? vf(i, j + 1, k) : vyp(i, k);
                            const double wf2 = (k + 1 < nz) ? wf(i, j, k + 1) : wzp(i, j);
                            const double div = std::abs((ur - uf(i, j, k)) / hx + (vt - vf(i, j, k)) / hy +
                                                        (wf2 - wf(i, j, k)) / hz);
                            const bool on_seam = (axn && i == 0) || (axp && i == nx - 1) || (ayn && j == 0) ||
                                                 (ayp && j == ny - 1) || (azn && k == 0) || (azp && k == nz - 1);
                            if (on_seam)
                                max_div_seam = std::max(max_div_seam, div);
                            else
                                max_div_inner = std::max(max_div_inner, div);
                        }
                    }
                }
            }

            check_le(tag + " NS3D max|div| interior", max_div_inner, 1.0e-10);
            check_le(tag + " NS3D max|div| seam", max_div_seam, 1.0e-10);
        };

        run_ns3d_split("NS3D-X-unequal", LocationType::XPositive, 6, 6, 6, 0.06, 0.12, 0.18, 6, 6, 6, 0.12, 0.12, 0.18);
        run_ns3d_split("NS3D-Y-unequal", LocationType::YPositive, 6, 6, 6, 0.18, 0.06, 0.12, 6, 6, 6, 0.18, 0.12, 0.12);
        run_ns3d_split("NS3D-Z-unequal", LocationType::ZPositive, 6, 6, 6, 0.18, 0.12, 0.06, 6, 6, 6, 0.18, 0.12, 0.12);
        run_ns3d_split("NS3D-X-iso", LocationType::XPositive, 6, 6, 6, 0.12, 0.12, 0.12, 6, 6, 6, 0.12, 0.12, 0.12);
    }
} // namespace

int main()
{
    test_3d_poisson_seams();
    test_3d_ns_projection();

    std::cout << "\nSummary: " << (g_total_checks - g_failed_checks) << "/" << g_total_checks << " passed."
              << std::endl;
    return (g_failed_checks == 0) ? 0 : 1;
}
