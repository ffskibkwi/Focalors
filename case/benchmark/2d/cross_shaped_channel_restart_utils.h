#pragma once

#include "io/case_base.hpp"
#include "io/common.h"
#include "io/csv_writer_2d.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace CrossSlotRestart
{
    struct FinalFieldRestartInfo
    {
        bool        enabled = false;
        std::string source_root;
        std::string final_dir;
        int         step = 0;
    };

    inline bool has_restart_request(const CaseBase& case_param)
    {
        return !case_param.savepoint_root_to_read.empty() && case_param.savepoint_root_to_read != "invalid";
    }

    inline fs::path resolve_final_dir(const std::string& source_root)
    {
        fs::path source_path(source_root);
        if (fs::is_directory(source_path / "final"))
            return source_path / "final";
        if (source_path.filename() == "final" && fs::is_directory(source_path))
            return source_path;

        throw std::runtime_error(
            "Restart source must be a run root containing final/ or the final/ directory itself: " + source_root);
    }

    inline int detect_latest_final_step(const fs::path& final_dir, const std::string& primary_var = "u")
    {
        const std::regex pattern("^" + primary_var + "_([0-9]+)_A1\\.csv$");
        int              latest_step = -1;

        for (const auto& entry : fs::directory_iterator(final_dir))
        {
            if (!entry.is_regular_file())
                continue;

            std::smatch       match;
            const std::string name = entry.path().filename().string();
            if (!std::regex_match(name, match, pattern))
                continue;

            latest_step = std::max(latest_step, std::stoi(match[1].str()));
        }

        if (latest_step < 0)
            throw std::runtime_error("Failed to detect final-field step from " + final_dir.string());

        return latest_step;
    }

    inline FinalFieldRestartInfo resolve_final_field_restart(const CaseBase&    case_param,
                                                             const std::string& primary_var = "u")
    {
        FinalFieldRestartInfo info;
        if (!has_restart_request(case_param))
            return info;

        const fs::path final_dir = resolve_final_dir(case_param.savepoint_root_to_read);
        const int      step =
            case_param.step_to_read > 0 ? case_param.step_to_read : detect_latest_final_step(final_dir, primary_var);

        const fs::path probe = final_dir / (primary_var + "_" + std::to_string(step) + "_A1.csv");
        if (!fs::exists(probe))
            throw std::runtime_error("Restart probe file does not exist: " + probe.string());

        info.enabled     = true;
        info.source_root = fs::absolute(final_dir.parent_path()).string();
        info.final_dir   = fs::absolute(final_dir).string();
        info.step        = step;
        return info;
    }

    inline void record_restart_metadata(IO::ParasRecord& paras_record, const FinalFieldRestartInfo& info)
    {
        paras_record.record("restart_from_final_field_enabled", info.enabled ? 1 : 0)
            .record("restart_from_final_field_source_root", info.enabled ? info.source_root : std::string(""))
            .record("restart_from_final_field_final_dir", info.enabled ? info.final_dir : std::string(""))
            .record("restart_from_final_field_step", info.enabled ? info.step : 0);
    }

    struct RestartPressureMetadata
    {
        std::string pressure_field_kind;
        double      dt_last          = 0.0;
        bool        has_paras_record = false;
    };

    inline std::string trim_restart_token(const std::string& input)
    {
        std::size_t start = 0;
        while (start < input.size() && std::isspace(static_cast<unsigned char>(input[start])))
            ++start;
        std::size_t end = input.size();
        while (end > start && std::isspace(static_cast<unsigned char>(input[end - 1])))
            --end;
        return input.substr(start, end - start);
    }

    inline std::string unquote_restart_token(const std::string& input)
    {
        std::string s = trim_restart_token(input);
        if (!s.empty() && s.back() == ';')
            s = trim_restart_token(s.substr(0, s.size() - 1));
        if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\'')))
            s = s.substr(1, s.size() - 2);
        return trim_restart_token(s);
    }

    inline RestartPressureMetadata read_restart_pressure_metadata(const FinalFieldRestartInfo& info)
    {
        RestartPressureMetadata meta;
        if (!info.enabled)
            return meta;

        const fs::path paras_path = fs::path(info.source_root) / "paras_record.m";
        if (fs::is_regular_file(paras_path))
        {
            meta.has_paras_record = true;
            std::ifstream in(paras_path);
            std::string   line;
            while (std::getline(in, line))
            {
                const std::size_t eq_pos = line.find('=');
                if (eq_pos == std::string::npos)
                    continue;
                const std::string key = trim_restart_token(line.substr(0, eq_pos));
                const std::string val = unquote_restart_token(line.substr(eq_pos + 1));
                if (key == "pressure_field_kind")
                {
                    meta.pressure_field_kind = val;
                }
                else if (key == "dt_last")
                {
                    try
                    {
                        const double parsed = std::stod(val);
                        if (std::isfinite(parsed) && parsed > 0.0)
                            meta.dt_last = parsed;
                    }
                    catch (...)
                    {}
                }
            }
        }

        if (meta.dt_last <= 0.0)
        {
            const fs::path summary_path = fs::path(info.source_root) / "stability_summary.csv";
            if (fs::is_regular_file(summary_path))
            {
                std::ifstream in(summary_path);
                std::string   header_line, data_line;
                if (std::getline(in, header_line) && std::getline(in, data_line))
                {
                    auto split_csv = [](const std::string& row) {
                        std::vector<std::string> cols;
                        std::stringstream        ss(row);
                        std::string              item;
                        while (std::getline(ss, item, ','))
                            cols.push_back(trim_restart_token(item));
                        return cols;
                    };
                    const auto headers = split_csv(header_line);
                    const auto values  = split_csv(data_line);
                    if (headers.size() == values.size())
                    {
                        auto try_col = [&](const std::string& col_name) -> bool {
                            for (std::size_t idx = 0; idx < headers.size(); ++idx)
                            {
                                if (headers[idx] == col_name)
                                {
                                    try
                                    {
                                        const double parsed = std::stod(values[idx]);
                                        if (std::isfinite(parsed) && parsed > 0.0)
                                        {
                                            meta.dt_last = parsed;
                                            return true;
                                        }
                                    }
                                    catch (...)
                                    {}
                                }
                            }
                            return false;
                        };
                        if (!try_col("dt_last"))
                            try_col("final_dt");
                    }
                }
            }
        }

        return meta;
    }

    inline void warm_start_from_final_field(const FinalFieldRestartInfo& info,
                                            Variable2D&                  u,
                                            Variable2D&                  v,
                                            Variable2D&                  p,
                                            Variable2D*                  phi             = nullptr,
                                            Variable2D*                  c               = nullptr,
                                            Variable2D*                  mu              = nullptr,
                                            Variable2D*                  tau_xx          = nullptr,
                                            Variable2D*                  tau_yy          = nullptr,
                                            Variable2D*                  tau_xy          = nullptr,
                                            bool                         allow_missing_p = false,
                                            bool*                        loaded_p_out    = nullptr)
    {
        if (loaded_p_out != nullptr)
            *loaded_p_out = false;
        if (!info.enabled)
            return;

        const std::string step_tag = std::to_string(info.step);
        if (!IO::read_csv(u, info.final_dir + "/u_" + step_tag))
            throw std::runtime_error("Failed to load restart velocity u from " + info.final_dir);
        if (!IO::read_csv(v, info.final_dir + "/v_" + step_tag))
            throw std::runtime_error("Failed to load restart velocity v from " + info.final_dir);

        const fs::path p_probe = fs::path(info.final_dir) / ("p_" + step_tag + "_A1.csv");
        if (fs::exists(p_probe))
        {
            if (!IO::read_csv(p, info.final_dir + "/p_" + step_tag))
                throw std::runtime_error("Failed to load restart pressure p from " + info.final_dir);
            if (loaded_p_out != nullptr)
                *loaded_p_out = true;
        }
        else if (!allow_missing_p)
        {
            throw std::runtime_error("Failed to load restart pressure p from " + info.final_dir);
        }

        if (phi != nullptr)
        {
            const fs::path phi_probe = fs::path(info.final_dir) / ("phi_" + step_tag + "_A1.csv");
            if (fs::exists(phi_probe) && !IO::read_csv(*phi, info.final_dir + "/phi_" + step_tag))
                throw std::runtime_error("Failed to load restart electric potential phi from " + info.final_dir);
        }

        if (c != nullptr)
        {
            const fs::path c_probe = fs::path(info.final_dir) / ("c_" + step_tag + "_A1.csv");
            if (fs::exists(c_probe) && !IO::read_csv(*c, info.final_dir + "/c_" + step_tag))
                throw std::runtime_error("Failed to load restart scalar c from " + info.final_dir);
        }

        if (mu != nullptr)
        {
            const fs::path mu_probe = fs::path(info.final_dir) / ("mu_" + step_tag + "_A1.csv");
            if (fs::exists(mu_probe) && !IO::read_csv(*mu, info.final_dir + "/mu_" + step_tag))
                throw std::runtime_error("Failed to load restart viscosity mu from " + info.final_dir);
        }

        auto load_optional_field = [&](Variable2D* variable, const std::string& name) {
            if (variable == nullptr)
                return;
            const fs::path probe = fs::path(info.final_dir) / (name + "_" + step_tag + "_A1.csv");
            if (fs::exists(probe) && !IO::read_csv(*variable, info.final_dir + "/" + name + "_" + step_tag))
                throw std::runtime_error("Failed to load restart field " + name + " from " + info.final_dir);
        };
        load_optional_field(tau_xx, "tau_xx");
        load_optional_field(tau_yy, "tau_yy");
        load_optional_field(tau_xy, "tau_xy");
    }

    template<typename SolverT>
    inline void configure_restart_pressure_for_incremental(const FinalFieldRestartInfo& info,
                                                           bool                         loaded_p,
                                                           SolverT&                     ns_solver)
    {
        if (!info.enabled)
            return;

        ns_solver.reset_time_history();
        if (!ns_solver.is_incremental_pressure())
            return;

        if (!loaded_p)
        {
            std::cout << "[Restart Pressure] Restart source has no pressure field; cold-starting p_phys from 0."
                      << std::endl;
            ns_solver.zero_physical_pressure();
            return;
        }

        const RestartPressureMetadata meta = read_restart_pressure_metadata(info);
        if (meta.pressure_field_kind == "p_phys")
        {
            std::cout << "[Restart Pressure] Source pressure_field_kind=p_phys -> initialized p_phys directly."
                      << std::endl;
            ns_solver.init_physical_pressure_from_p_var(1.0);
        }
        else if (meta.pressure_field_kind == "p_hat_dt" && meta.dt_last > 0.0)
        {
            std::cout << "[Restart Pressure] Source pressure_field_kind=p_hat_dt, dt_last=" << meta.dt_last
                      << " -> recovered p_phys = p / dt_last." << std::endl;
            ns_solver.init_physical_pressure_from_p_var(1.0 / meta.dt_last);
        }
        else
        {
            std::cout << "[Restart Pressure] Source pressure metadata missing or ambiguous (pressure_field_kind='"
                      << meta.pressure_field_kind << "', dt_last=" << meta.dt_last
                      << ") -> cold-starting p_phys from 0 without guessing." << std::endl;
            ns_solver.zero_physical_pressure();
        }
    }
} // namespace CrossSlotRestart
