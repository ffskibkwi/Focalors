#include "base/config.h"
#include "base/domain/domain2d.h"
#include "base/domain/geometry2d.h"
#include "base/domain/variable2d.h"
#include "base/field/field2.h"
#include "base/location_boundary.h"
#include "io/case_base.hpp"
#include "io/csv_handler.h"
#include "io/csv_writer_2d.h"
#include "ns/scalar_solver2d.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    struct ErrorStats
    {
        double l1   = 0.0;
        double l2   = 0.0;
        double linf = 0.0;
    };

    // Exact linear solution across x in [-1, 2]: c(x, y) = (x + 1) / 3 in [0, 1].
    // With u = 0 and uniform v = v0 (divergence-free), u*dc/dx + v*dc/dy = 0 and D*lap(c) = 0,
    // so c(x) is an exact steady solution across all 5 cross-slot subdomains and 4 internal seams.
    double exact_solution(double x, double) { return (x + 1.0) / 3.0; }

    bool is_adjacented(const Geometry2D& geo, Domain2DUniform* domain, LocationType loc)
    {
        return geo.adjacency.count(domain) != 0 && geo.adjacency.at(domain).count(loc) != 0;
    }

    ErrorStats compute_error(const Variable2D& c)
    {
        ErrorStats stats;

        double l1_sum = 0.0;
        double l2_sum = 0.0;
        double count  = 0.0;

        for (auto* domain : c.geometry->domains)
        {
            const field2& field = *c.field_map.at(domain);
            const double  ox    = domain->get_offset_x();
            const double  oy    = domain->get_offset_y();
            const double  hx    = domain->get_hx();
            const double  hy    = domain->get_hy();

            for (int i = 0; i < field.get_nx(); ++i)
            {
                for (int j = 0; j < field.get_ny(); ++j)
                {
                    const double x        = ox + (static_cast<double>(i) + 0.5) * hx;
                    const double y        = oy + (static_cast<double>(j) + 0.5) * hy;
                    const double diff     = field(i, j) - exact_solution(x, y);
                    const double abs_diff = std::abs(diff);

                    l1_sum += abs_diff;
                    l2_sum += diff * diff;
                    stats.linf = std::max(stats.linf, abs_diff);
                    count += 1.0;
                }
            }
        }

        stats.l1 = (count > 0.0) ? (l1_sum / count) : 0.0;
        stats.l2 = (count > 0.0) ? std::sqrt(l2_sum / count) : 0.0;
        return stats;
    }

    void fill_constant_buffers(Variable2D& var, double value)
    {
        for (auto& [domain, buffer_map] : var.buffer_map)
        {
            for (auto& [loc, buffer] : buffer_map)
            {
                const int length =
                    (loc == LocationType::XNegative || loc == LocationType::XPositive) ? domain->ny : domain->nx;
                std::fill(buffer, buffer + length, value);
            }
        }
    }

    class ScalarCrossSlotLinearBcCase : public CaseBase
    {
    public:
        ScalarCrossSlotLinearBcCase(int argc, char* argv[])
            : CaseBase(argc, argv)
        {}

        void read_paras() override
        {
            CaseBase::read_paras();

            IO::read_number(para_map, "n", n);
            IO::read_number(para_map, "num_steps", num_steps);
            IO::read_number(para_map, "dt", dt);
            IO::read_number(para_map, "v0", v0);
            IO::read_number(para_map, "diffusivity", diffusivity);
            IO::read_number(para_map, "tolerance", tolerance);

            if (n < 8)
                throw std::runtime_error("n must be >= 8");
            if (num_steps < 1)
                throw std::runtime_error("num_steps must be >= 1");
            if (dt <= 0.0)
                throw std::runtime_error("dt must be > 0");
            if (diffusivity < 0.0)
                throw std::runtime_error("diffusivity must be >= 0");
            if (tolerance <= 0.0)
                throw std::runtime_error("tolerance must be > 0");
        }

        bool record_paras() override
        {
            if (!CaseBase::record_paras())
                return false;

            paras_record.record("n", n)
                .record("num_steps", num_steps)
                .record("dt", dt)
                .record("v0", v0)
                .record("diffusivity", diffusivity)
                .record("tolerance", tolerance)
                .record("num_domains", 5)
                .record("scheme", "quick");
            return true;
        }

        int    n           = 32;
        int    num_steps   = 100;
        double dt          = 1e-3;
        double v0          = 0.5;
        double diffusivity = 1e-3;
        double tolerance   = 1e-10;
    };
} // namespace

int main(int argc, char* argv[])
{
    ScalarCrossSlotLinearBcCase case_param(argc, argv);
    case_param.read_paras();
    case_param.record_paras();

    EnvironmentConfig& env_cfg = EnvironmentConfig::Get();
    env_cfg.showCurrentStep    = false;
    env_cfg.showGmresRes       = false;
    env_cfg.debugOutputDir     = case_param.root_dir;

    TimeAdvancingConfig& time_cfg = TimeAdvancingConfig::Get();
    time_cfg.dt                   = case_param.dt;
    time_cfg.num_iterations       = case_param.num_steps;

    // True 5-domain cross-slot: A2 = [0,1]x[0,1], A1 = [-1,0]x[0,1], A3 = [1,2]x[0,1],
    // A4 = [0,1]x[-1,0], A5 = [0,1]x[1,2].
    Geometry2D      geo;
    Domain2DUniform A1(case_param.n, case_param.n, 1.0, 1.0, "A1");
    Domain2DUniform A2(case_param.n, case_param.n, 1.0, 1.0, "A2");
    Domain2DUniform A3(case_param.n, case_param.n, 1.0, 1.0, "A3");
    Domain2DUniform A4(case_param.n, case_param.n, 1.0, 1.0, "A4");
    Domain2DUniform A5(case_param.n, case_param.n, 1.0, 1.0, "A5");

    geo.connect(&A2, LocationType::XNegative, &A1);
    geo.connect(&A2, LocationType::XPositive, &A3);
    geo.connect(&A2, LocationType::YNegative, &A4);
    geo.connect(&A2, LocationType::YPositive, &A5);
    geo.axis(&A2, LocationType::XNegative);
    geo.axis(&A2, LocationType::YNegative);

    const std::vector<Domain2DUniform*> domains = {&A1, &A2, &A3, &A4, &A5};
    const std::vector<LocationType>     dirs    = {
        LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};

    Variable2D u("u"), v("v"), c("c");
    u.set_geometry(geo);
    v.set_geometry(geo);
    c.set_geometry(geo);

    field2 u_A1, u_A2, u_A3, u_A4, u_A5;
    field2 v_A1, v_A2, v_A3, v_A4, v_A5;
    field2 c_A1, c_A2, c_A3, c_A4, c_A5;

    u.set_x_edge_field(&A1, u_A1);
    u.set_x_edge_field(&A2, u_A2);
    u.set_x_edge_field(&A3, u_A3);
    u.set_x_edge_field(&A4, u_A4);
    u.set_x_edge_field(&A5, u_A5);

    v.set_y_edge_field(&A1, v_A1);
    v.set_y_edge_field(&A2, v_A2);
    v.set_y_edge_field(&A3, v_A3);
    v.set_y_edge_field(&A4, v_A4);
    v.set_y_edge_field(&A5, v_A5);

    c.set_center_field(&A1, c_A1);
    c.set_center_field(&A2, c_A2);
    c.set_center_field(&A3, c_A3);
    c.set_center_field(&A4, c_A4);
    c.set_center_field(&A5, c_A5);

    // X outer boundaries get exact Dirichlet values of c(x); Y outer boundaries get zero-Neumann (dc/dy = 0).
    for (auto* domain : domains)
    {
        for (LocationType loc : dirs)
        {
            if (is_adjacented(geo, domain, loc))
                continue;
            if (loc == LocationType::XNegative || loc == LocationType::XPositive)
            {
                c.set_boundary_type(domain, loc, PDEBoundaryType::Dirichlet);
                c.set_boundary_value(domain, loc, exact_solution);
            }
            else
            {
                c.set_boundary_type(domain, loc, PDEBoundaryType::Neumann);
                c.set_boundary_value(domain, loc, 0.0);
            }
        }
    }

    for (auto* domain : domains)
    {
        u.field_map[domain]->clear(0.0);
        v.field_map[domain]->clear(case_param.v0);
    }
    fill_constant_buffers(u, 0.0);
    fill_constant_buffers(v, case_param.v0);

    c.set_value(exact_solution);

    ScalarSolver2D solver(&u, &v, &c, case_param.diffusivity, DifferenceSchemeType::Conv_QUICK_Diff_Center2nd);
    solver.variable_check();

    for (int step = 0; step < case_param.num_steps; ++step)
        solver.solve();

    const ErrorStats error = compute_error(c);
    const bool       pass  = std::isfinite(error.linf) && error.linf <= case_param.tolerance;

    CSVHandler summary_file(case_param.root_dir + "/summary");
    summary_file.stream << "n,num_domains,num_steps,dt,v0,diffusivity,l1,l2,linf,tolerance,pass\n";
    summary_file.stream << case_param.n << ",5," << case_param.num_steps << ',' << case_param.dt << ','
                        << case_param.v0 << ',' << case_param.diffusivity << ',' << error.l1 << ',' << error.l2 << ','
                        << error.linf << ',' << case_param.tolerance << ',' << (pass ? 1 : 0) << '\n';

    IO::write_csv(c, case_param.root_dir + "/scalar_final");

    std::cout << std::setprecision(16) << "scalar_cross_slot_linear_bc (5-domain, v0=" << case_param.v0
              << "): L1=" << error.l1 << ", L2=" << error.l2 << ", Linf=" << error.linf
              << ", tolerance=" << case_param.tolerance << ", pass=" << pass << std::endl;

    return pass ? 0 : 2;
}
