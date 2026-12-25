#pragma once

#include "io/case_base.hpp"
#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

/**
 * @brief Case class for Cross-Shaped Channel 2D simulation.
 *
 * Manages parameters specific to the cross-shaped channel geometry and flow conditions.
 * Supports both Newtonian and Non-Newtonian fluid parameters.
 */
class CrossShapedChannel2DCase : public CaseBase
{
public:
    static constexpr double POWERLAW_ETA_C = 0.00604;
    static constexpr double CARREAU_ETA_C  = 0.00596;
    static constexpr double CASSON_ETA_C   = 0.00514;
    static constexpr double POWERLAW_N     = 0.708;
    static constexpr double CARREAU_N      = 0.3568;
    static constexpr double CASSON_MU      = 0.00276;
    static constexpr double CASSON_TAU0    = 0.0108;

    CrossShapedChannel2DCase(int argc, char* argv[])
        : CaseBase(argc, argv)
    {}

    void read_paras() override
    {
        CaseBase::read_paras();

        // Grid and Geometry Parameters
        IO::read_number(para_map, "h", h);
        IO::read_number(para_map, "lx_2", lx_2);
        IO::read_number(para_map, "ly_2", ly_2);
        IO::read_number(para_map, "lx_1", lx_1);
        IO::read_number(para_map, "lx_3", lx_3);
        IO::read_number(para_map, "ly_4", ly_4);
        IO::read_number(para_map, "ly_5", ly_5);
        double requested_io_width_ratio = 0.0;
        if (IO::read_number(para_map, "io_width_ratio", requested_io_width_ratio))
        {
            if (requested_io_width_ratio <= 0.0)
                throw std::runtime_error("io_width_ratio must be > 0.");
            ly_2 = lx_2 * requested_io_width_ratio;
        }
        std::cout << "1" << std::endl;

        // Physics Parameters
        IO::read_number(para_map, "Re", Re);
        IO::read_number(para_map, "U0", U0);
        IO::read_number(para_map, "diameter", diameter);
        update_derived_geometry_scales();

        // MHD Parameters
        IO::read_number(para_map, "Ha", Ha);
        IO::read_number(para_map, "B0", B0);
        IO::read_number(para_map, "sigma", sigma);
        IO::read_number(para_map, "Bx", Bx);
        IO::read_number(para_map, "By", By);
        IO::read_number(para_map, "Bz", Bz);

        // Time Stepping
        IO::read_number(para_map, "dt_factor", dt_factor);
        IO::read_number(para_map, "startup_dt_factor", startup_dt_factor);
        IO::read_number(para_map, "startup_t_end", startup_t_end);
        IO::read_number(para_map, "T_total", T_total);
        IO::read_number(para_map, "pv_output_step", pv_output_step);
        IO::read_number(para_map, "pv_output_t_start", pv_output_t_start);
        time_scheme_explicit = IO::read_string(para_map, "time_scheme", time_scheme);
        std::transform(time_scheme.begin(), time_scheme.end(), time_scheme.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (time_scheme == "forward_euler" || time_scheme == "euler")
            time_scheme = "fe";
        else if (time_scheme == "ab3c_ab2d")
            time_scheme = "ab3_ab2";
        if (time_scheme != "fe" && time_scheme != "ab2" && time_scheme != "ab3_ab2")
            throw std::runtime_error("Unsupported time_scheme: " + time_scheme + " (supported: fe, ab2, ab3_ab2)");
        incremental_pressure_explicit = IO::read_number(para_map, "incremental_pressure", incremental_pressure);
        if (incremental_pressure != 0 && incremental_pressure != 1)
            throw std::runtime_error("incremental_pressure must be 0 or 1.");

        // Solver Parameters
        IO::read_number(para_map, "gmres_m", gmres_m);
        IO::read_number(para_map, "gmres_tol", gmres_tol);
        IO::read_number(para_map, "gmres_max_iter", gmres_max_iter);

        // Non-Newtonian Parameters (Optional, with defaults)
        IO::read_number(para_map, "model_type", model_type);
        const bool has_n_index = IO::read_number(para_map, "n_index", n_index);
        if (!has_n_index)
        {
            n_index = (model_type == 2) ? CARREAU_N : ((model_type == 3) ? 1.0 : POWERLAW_N);
        }
        IO::read_number(para_map, "mu_0", mu_0);
        IO::read_number(para_map, "mu_inf", mu_inf);
        IO::read_number(para_map, "lambda", lambda);
        IO::read_number(para_map, "a", a);
        IO::read_number(para_map, "casson_mu", casson_mu);
        IO::read_number(para_map, "casson_tau0", casson_tau0);

        // Non-Newtonian parameters actually used by config setters
        IO::read_number(para_map, "k_pl", k_pl);
        IO::read_number(para_map, "mu_min_pl", mu_min_pl);
        IO::read_number(para_map, "mu_max_pl", mu_max_pl);
        if (!IO::read_number(para_map, "mu_ref", mu_ref))
        {
            mu_ref = (model_type == 2) ? CARREAU_ETA_C : ((model_type == 3) ? CASSON_ETA_C : POWERLAW_ETA_C);
        }
        IO::read_bool(para_map, "use_dimensionless_viscosity", use_dimensionless_viscosity);
        if (!IO::read_number(para_map, "gamma_ref", gamma_ref))
        {
            gamma_ref = use_dimensionless_viscosity ? (U0 / ((diameter > 0.0) ? diameter : 1.0)) : 1.0;
        }
        IO::read_number(para_map, "viscosity_relax_alpha", viscosity_relax_alpha);
    }

    bool record_paras() override
    {
        if (!CaseBase::record_paras())
            return false;

        paras_record.record("h", h)
            .record("lx_2", lx_2)
            .record("ly_2", ly_2)
            .record("lx_1", lx_1)
            .record("lx_3", lx_3)
            .record("ly_4", ly_4)
            .record("ly_5", ly_5)
            .record("Re", Re)
            .record("Re_inlet_width", Re_inlet_width)
            .record("Re_outlet_width", Re_outlet_width)
            .record_high_precision("U0", U0)
            .record("diameter", diameter)
            .record("inlet_width", inlet_width)
            .record("outlet_width", outlet_width)
            .record("io_width_ratio", io_width_ratio)
            .record("Ha", Ha)
            .record("B0", B0)
            .record_high_precision("sigma", sigma)
            .record("Bx", Bx)
            .record("By", By)
            .record("Bz", Bz)
            .record("dt_factor", dt_factor)
            .record("startup_dt_factor", startup_dt_factor)
            .record("startup_t_end", startup_t_end)
            .record("T_total", T_total)
            .record("pv_output_step", pv_output_step)
            .record("pv_output_t_start", pv_output_t_start)
            .record("gmres_m", gmres_m)
            .record("gmres_tol", gmres_tol)
            .record("gmres_max_iter", gmres_max_iter)
            .record("model_type", model_type)
            .record("n_index", n_index)
            .record("mu_0", mu_0)
            .record("mu_inf", mu_inf)
            .record("lambda", lambda)
            .record("a", a)
            .record("casson_mu", casson_mu)
            .record("casson_tau0", casson_tau0)
            .record("k_pl", k_pl)
            .record("mu_min_pl", mu_min_pl)
            .record("mu_max_pl", mu_max_pl)
            .record_high_precision("mu_ref", mu_ref)
            .record_high_precision("gamma_ref", gamma_ref)
            .record("use_dimensionless_viscosity", use_dimensionless_viscosity ? 1 : 0)
            .record("viscosity_relax_alpha", viscosity_relax_alpha);

        return true;
    }

    void update_derived_geometry_scales()
    {
        if (lx_2 <= 0.0 || ly_2 <= 0.0 || diameter <= 0.0)
            return;

        io_width_ratio = ly_2 / lx_2;
        inlet_width    = diameter;
        outlet_width   = diameter / io_width_ratio;
        Re_inlet_width = Re;
        Re_outlet_width = Re / io_width_ratio;
    }

    // Grid Spacing
    double h = 0.01;

    // Geometry Dimensions
    double lx_2 = 1.0;
    double ly_2 = 1.0;
    double lx_1 = 15.0;
    double lx_3 = 15.0;
    double ly_4 = 15.0;
    double ly_5 = 15.0;

    // Physics
    double Re              = 100.0;
    double Re_inlet_width  = 100.0;
    double Re_outlet_width = 100.0;
    double U0              = 1.0;
    double diameter        = 0.01; // Physical inlet width.
    double inlet_width     = 0.01;
    double outlet_width    = 0.01;
    double io_width_ratio  = 1.0;  // ly_2 / lx_2.

    // MHD Parameters
    double Ha    = 10.0; // Hartmann number
    double B0    = 1.0;  // Magnetic field magnitude
    double sigma = 0.0;  // Effective conductivity (for record only)
    double Bx    = 0.0;  // Magnetic field x-component
    double By    = 1.0;  // Magnetic field y-component
    double Bz    = 0.0;  // Magnetic field z-component

    // Time Stepping
    double dt_factor = 0.1; // dt = dt_factor * h
    double startup_dt_factor =
        -1.0;                    // Optional startup dt factor. Disabled when <= 0. Use a smaller value than dt_factor.
    double startup_t_end  = 0.0; // Optional startup segment end time. Disabled when <= 0.
    double T_total           = 105.0; // 70 * 1.5
    int    pv_output_step    = 0;     // 循环输出时刻间隔步数 (0 表示使用 num_iterations/10)
    double pv_output_t_start = 0.0;   // 开始写入全场快照的最小无量纲时间（<=0 表示全程按 pv_output_step 写入）
    std::string time_scheme                   = "ab3_ab2";
    int         incremental_pressure          = 1;
    bool        time_scheme_explicit          = false;
    bool        incremental_pressure_explicit = false;

    // Solver Settings
    int    gmres_m        = 20;
    double gmres_tol      = 1.e-8;
    int    gmres_max_iter = 100;

    // Non-Newtonian Model Parameters
    int    model_type  = 1;          // 0: Newtonian, 1: Power Law (paper default), 2: Carreau, 3: Casson
    double n_index     = POWERLAW_N; // Power-law index (paper)
    double mu_0        = 0.056;      // Zero-shear viscosity (Bird/Carreau)
    double mu_inf      = 0.00345;    // Infinite-shear viscosity (Bird/Carreau)
    double lambda      = 3.313;      // Relaxation time (paper Bird-Carreau)
    double a           = 2.0;        // Carreau model parameter
    double casson_mu   = CASSON_MU;
    double casson_tau0 = CASSON_TAU0;

    // Non-Newtonian parameters actually used by config setters
    double k_pl                        = 0.017;   // Power-law consistency index (paper)
    double mu_min_pl                   = 0.00345; // Power-Law viscosity lower limit
    double mu_max_pl                   = 0.056;   // Power-Law viscosity upper limit
    double mu_ref                      = POWERLAW_ETA_C;
    double gamma_ref                   = 1.0;
    bool   use_dimensionless_viscosity = true;
    double viscosity_relax_alpha       = 1.0;
};
