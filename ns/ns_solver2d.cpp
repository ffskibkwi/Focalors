#include "ns_solver2d.h"
#include "boundary_2d_utils.h"
#include "mhd_module_2d_mac.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

TimeScheme2D parse_time_scheme_2d(const std::string& scheme_name)
{
    std::string key = scheme_name;
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "fe" || key == "forward_euler" || key == "euler")
        return TimeScheme2D::FE;
    if (key == "ab2")
        return TimeScheme2D::AB2;
    if (key == "ab3_ab2" || key == "ab3c_ab2d")
        return TimeScheme2D::AB3_AB2;
    throw std::runtime_error("Unknown time_scheme: " + scheme_name + " (supported: fe, ab2, ab3_ab2)");
}

std::string time_scheme_2d_name(TimeScheme2D scheme)
{
    switch (scheme)
    {
        case TimeScheme2D::FE:
            return "fe";
        case TimeScheme2D::AB2:
            return "ab2";
        case TimeScheme2D::AB3_AB2:
            return "ab3_ab2";
        default:
            throw std::runtime_error("Invalid TimeScheme2D value");
    }
}

ConcatNSSolver2D::ConcatNSSolver2D(Variable2D*            in_u_var,
                                   Variable2D*            in_v_var,
                                   Variable2D*            in_p_var,
                                   ConcatPoissonSolver2D* in_p_solver)
    : u_var(in_u_var)
    , v_var(in_v_var)
    , p_var(in_p_var)
    , p_solver(in_p_solver)
    , xneg_ypos_corner_map(v_var->xneg_ypos_corner_map)
    , xpos_yneg_corner_map(u_var->xpos_yneg_corner_map)
{
    TimeAdvancingConfig& time_cfg    = TimeAdvancingConfig::Get();
    PhysicsConfig&       physics_cfg = PhysicsConfig::Get();

    dt      = time_cfg.dt;
    num_it  = time_cfg.num_iterations;
    corr_it = time_cfg.corr_iter;

    nu = physics_cfg.nu;

    // check u v p share one geometry
    if (u_var->geometry != v_var->geometry || u_var->geometry != p_var->geometry)
        throw std::runtime_error("ConcatNSSolver2D: u v p do not share one geometry");

    // geometry double check
    if (u_var->geometry == nullptr)
        throw std::runtime_error("ConcatNSSolver2D: u->geometry is null");
    if (!u_var->geometry->is_checked)
        u_var->geometry->check();
    if (u_var->geometry->tree_root == nullptr || u_var->geometry->tree_map.empty())
        u_var->geometry->solve_prepare();

    domains   = u_var->geometry->domains;
    adjacency = u_var->geometry->adjacency;

    u_field_map = u_var->field_map;
    v_field_map = v_var->field_map;
    p_field_map = p_var->field_map;

    u_buffer_map = u_var->buffer_map;
    v_buffer_map = v_var->buffer_map;
    p_buffer_map = p_var->buffer_map;

    // Construct the temp field for each domain
    for (auto& [domain, field] : u_field_map)
        u_temp_field_map[domain] = new field2(field->get_nx(), field->get_ny(), field->get_name() + "_temp");
    for (auto& [domain, field] : v_field_map)
        v_temp_field_map[domain] = new field2(field->get_nx(), field->get_ny(), field->get_name() + "_temp");

    // update boundary for first step
    phys_boundary_update();
    nondiag_shared_boundary_update();
    diag_shared_boundary_update();
}

void ConcatNSSolver2D::init_mhd(Variable2D* in_phi_var)
{
    PhysicsConfig& physics_cfg = PhysicsConfig::Get();
    if (!physics_cfg.enable_mhd)
        return;

    if (!mhd_module)
        mhd_module = std::unique_ptr<MHDModule2D>(new MHDModule2D(u_var, v_var));

    mhd_module->init(in_phi_var);
}

void ConcatNSSolver2D::init_sfd(const SFDConfig& cfg)
{
    SFDModule2D::validate_config(cfg);
    if (!cfg.enabled)
    {
        if (sfd_module)
            sfd_module->disable();
        return;
    }

    const PhysicsConfig& physics_cfg = PhysicsConfig::Get();
    if ((mu_var != nullptr || physics_cfg.model_type != 0) && physics_cfg.viscosity_relax_alpha < 1.0)
    {
        throw std::invalid_argument(
            "ConcatNSSolver2D::init_sfd: SFD cannot be combined with viscosity under-relaxation "
            "(viscosity_relax_alpha < 1.0); set viscosity_relax_alpha = 1.0 for exact constitutive fixed-point "
            "equivalence.");
    }

    if (!sfd_module)
        sfd_module = std::make_unique<SFDModule2D>(u_var, v_var, cfg);
    else
        sfd_module->init(u_var, v_var, cfg);
}

void ConcatNSSolver2D::disable_sfd()
{
    if (sfd_module)
        sfd_module->disable();
}

bool ConcatNSSolver2D::is_sfd_enabled() const
{
    return sfd_module && sfd_module->is_enabled();
}

void ConcatNSSolver2D::reset_sfd_filter()
{
    if (sfd_module)
        sfd_module->reset_filter();
}

void ConcatNSSolver2D::sync_sfd_filter_to_current()
{
    if (sfd_module)
        sfd_module->sync_filter_to_current();
}

bool ConcatNSSolver2D::write_sfd_filter_csv(const std::string& dir, const std::string& step_tag) const
{
    return sfd_module ? sfd_module->write_filter_csv(dir, step_tag) : false;
}

bool ConcatNSSolver2D::read_sfd_filter_csv(const std::string& dir, const std::string& step_tag)
{
    return sfd_module ? sfd_module->read_filter_csv(dir, step_tag) : false;
}

SFDMetrics ConcatNSSolver2D::get_last_sfd_metrics() const
{
    return sfd_module ? sfd_module->get_last_metrics() : SFDMetrics{};
}

void ConcatNSSolver2D::apply_sfd_if_enabled()
{
    if (!sfd_module || !sfd_module->is_enabled())
        return;

    sfd_module->apply(dt);
    phys_boundary_update();
    nondiag_shared_boundary_update();
    diag_shared_boundary_update();
}

void ConcatNSSolver2D::setTimeStep(double in_dt)
{
    dt = in_dt;
    if (mhd_module)
        mhd_module->setTimeStep(in_dt);
}

void ConcatNSSolver2D::set_time_scheme(TimeScheme2D scheme)
{
    if (scheme != time_scheme)
    {
        time_scheme = scheme;
        reset_time_history();
    }
    if (time_scheme != TimeScheme2D::FE)
        ensure_multistep_storage();
}

void ConcatNSSolver2D::set_incremental_pressure(bool enable)
{
    incremental_pressure = enable;
    if (incremental_pressure)
        ensure_p_phys_storage();
}

void ConcatNSSolver2D::reset_time_history()
{
    time_history_count = 0;
    conv_slot_p1       = 0;
    dt_prev1           = 0.0;
    dt_prev2           = 0.0;
}

void ConcatNSSolver2D::ensure_multistep_storage()
{
    if (!hist_u_map.empty())
        return;

    for (auto* domain : domains)
    {
        const field2& u          = *u_field_map.at(domain);
        const int     nx         = u.get_nx();
        const int     ny         = u.get_ny();
        const size_t  row_stride = static_cast<size_t>(ny) * 3u;
        const size_t  n_tot      = static_cast<size_t>(nx) * row_stride;
        auto&         hu         = hist_u_map[domain];
        auto&         hv         = hist_v_map[domain];
        hu.resize(n_tot);
        hv.resize(n_tot);

        // Parallel first-touch initialization matching compute domain partitioning
        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx; ++i)
        {
            const size_t base = static_cast<size_t>(i) * row_stride;
            for (size_t k = 0; k < row_stride; ++k)
            {
                hu[base + k] = 0.0;
                hv[base + k] = 0.0;
            }
        }
    }
}

void ConcatNSSolver2D::compute_multistep_weights(double& c0, double& c1, double& c2, double& d0, double& d1) const
{
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::runtime_error("ConcatNSSolver2D::compute_multistep_weights: dt must be positive finite");

    c0 = 1.0;
    c1 = 0.0;
    c2 = 0.0;
    d0 = 1.0;
    d1 = 0.0;

    if (time_history_count < 1)
        return;

    if (!(dt_prev1 > 0.0) || !std::isfinite(dt_prev1))
        throw std::runtime_error("ConcatNSSolver2D::compute_multistep_weights: invalid dt_prev1");

    const double w1 = dt / dt_prev1;
    d0              = 1.0 + 0.5 * w1;
    d1              = -0.5 * w1;

    if (time_scheme == TimeScheme2D::AB3_AB2 && time_history_count >= 2)
    {
        if (!(dt_prev2 > 0.0) || !std::isfinite(dt_prev2))
            throw std::runtime_error("ConcatNSSolver2D::compute_multistep_weights: invalid dt_prev2");

        const double w2 = dt_prev1 / dt_prev2;
        const double q  = w1 * (2.0 * w1 + 3.0) / 6.0;
        c0              = 1.0 + 0.5 * w1 + (w2 / (1.0 + w2)) * q;
        c1              = -0.5 * w1 - w2 * q;
        c2              = (w2 * w2 / (1.0 + w2)) * q;
    }
    else
    {
        c0 = d0;
        c1 = d1;
        c2 = 0.0;
    }
}

FlowStabilityNumbers ConcatNSSolver2D::compute_cfl_fo_numbers() const
{
    FlowStabilityNumbers out;
    const bool           has_mu = (mu_var != nullptr && !mu_field_map.empty());

    double max_cfl = 0.0;
    double max_fo  = 0.0;
    double max_u   = 0.0;
    double max_v   = 0.0;
    double max_mu  = 0.0;

    for (auto* domain : domains)
    {
        const field2& u      = *u_field_map.at(domain);
        const field2& v      = *v_field_map.at(domain);
        const int     nx     = u.get_nx();
        const int     ny     = u.get_ny();
        const double  inv_hx = 1.0 / domain->hx;
        const double  inv_hy = 1.0 / domain->hy;

        const double* u_xpos_buf = u_buffer_map.at(domain).at(LocationType::XPositive);
        const double* v_ypos_buf = v_buffer_map.at(domain).at(LocationType::YPositive);

        double dom_cfl = 0.0;
        double dom_u   = 0.0;
        double dom_v   = 0.0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : dom_cfl, dom_u, dom_v) if (nx * ny >= 32768)
#endif
        for (int i = 0; i < nx; ++i)
        {
            const bool last_i = (i == nx - 1);
            for (int j = 0; j < ny; ++j)
            {
                const double u_l = u(i, j);
                const double u_r = last_i ? u_xpos_buf[j] : u(i + 1, j);
                const double v_b = v(i, j);
                const double v_t = (j == ny - 1) ? v_ypos_buf[i] : v(i, j + 1);

                const double uc  = 0.5 * (u_l + u_r);
                const double vc  = 0.5 * (v_b + v_t);
                const double cfl = dt * (std::abs(uc) * inv_hx + std::abs(vc) * inv_hy);
                dom_cfl          = std::max(dom_cfl, cfl);
                dom_u            = std::max(dom_u, std::max(std::abs(u_l), std::abs(u_r)));
                dom_v            = std::max(dom_v, std::max(std::abs(v_b), std::abs(v_t)));
            }
        }

        max_cfl = std::max(max_cfl, dom_cfl);
        max_u   = std::max(max_u, dom_u);
        max_v   = std::max(max_v, dom_v);

        const double inv_h2_sum = inv_hx * inv_hx + inv_hy * inv_hy;
        if (has_mu)
        {
            const field2& mu = *mu_field_map.at(domain);
            const auto    adj_it = adjacency.find(domain);
            const bool    has_xpos_adj =
                (adj_it != adjacency.end() && adj_it->second.find(LocationType::XPositive) != adj_it->second.end());
            const bool has_ypos_adj =
                (adj_it != adjacency.end() && adj_it->second.find(LocationType::YPositive) != adj_it->second.end());
            const bool include_top_right = (has_xpos_adj == has_ypos_adj);

            double dom_mu = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : dom_mu) if (nx * ny >= 32768)
#endif
            for (int i = 0; i <= nx; ++i)
            {
                const int j_end = (i == nx && !include_top_right) ? ny : (ny + 1);
                for (int j = 0; j < j_end; ++j)
                    dom_mu = std::max(dom_mu, mu(i, j));
            }
            max_mu = std::max(max_mu, dom_mu);
            max_fo = std::max(max_fo, dt * dom_mu * inv_h2_sum);
        }
        else
        {
            max_mu = std::max(max_mu, nu);
            max_fo = std::max(max_fo, dt * nu * inv_h2_sum);
        }
    }

    out.max_cfl = max_cfl;
    out.max_fo  = max_fo;
    out.max_u   = max_u;
    out.max_v   = max_v;
    out.max_mu  = max_mu;
    return out;
}

void ConcatNSSolver2D::variable_check()
{
    if (u_var->position_type != VariablePositionType::XFace)
        throw std::runtime_error("ConcatNSSolver2D: u->position_type is not XFace");
    if (v_var->position_type != VariablePositionType::YFace)
        throw std::runtime_error("ConcatNSSolver2D: v->position_type is not YFace");
    if (p_var->position_type != VariablePositionType::Center)
        throw std::runtime_error("ConcatNSSolver2D: p->position_type is not Center");
}

void ConcatNSSolver2D::raw_vorticity_update(Variable2D& vorticity_var) const
{
    raw_vorticity_update(*u_var, *v_var, vorticity_var);
}

void ConcatNSSolver2D::raw_vorticity_update(const Variable2D& u_var, const Variable2D& v_var, Variable2D& vorticity_var)
{
    if (u_var.geometry == nullptr || v_var.geometry == nullptr || vorticity_var.geometry == nullptr)
        throw std::runtime_error("raw_vorticity_update: variables must have geometry");
    if (u_var.geometry != v_var.geometry || u_var.geometry != vorticity_var.geometry)
        throw std::runtime_error("raw_vorticity_update: u, v, vorticity must share one geometry");
    if (u_var.position_type != VariablePositionType::XFace)
        throw std::runtime_error("raw_vorticity_update: u must be XFace");
    if (v_var.position_type != VariablePositionType::YFace)
        throw std::runtime_error("raw_vorticity_update: v must be YFace");
    if (vorticity_var.position_type != VariablePositionType::Center)
        throw std::runtime_error("raw_vorticity_update: vorticity output must be center-sized");

    for (auto* domain : u_var.geometry->domains)
    {
        const field2& u     = *u_var.field_map.at(domain);
        const field2& v     = *v_var.field_map.at(domain);
        field2&       omega = *vorticity_var.field_map.at(domain);

        const int nx = domain->get_nx();
        const int ny = domain->get_ny();
        if (u.get_nx() != nx || u.get_ny() != ny || v.get_nx() != nx || v.get_ny() != ny || omega.get_nx() != nx ||
            omega.get_ny() != ny)
            throw std::runtime_error("raw_vorticity_update: field size mismatch on domain " + domain->name);

        const double hx            = domain->get_hx();
        const double hy            = domain->get_hy();
        double*      v_xneg_buffer = v_var.buffer_map.at(domain).at(LocationType::XNegative);
        double*      u_yneg_buffer = u_var.buffer_map.at(domain).at(LocationType::YNegative);

        double hx_xneg_seam = hx;
        double hy_yneg_seam = hy;
        if (const auto adj_it = u_var.geometry->adjacency.find(domain); adj_it != u_var.geometry->adjacency.end())
        {
            if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
            {
                const double adj_hx = lit->second->get_hx();
                hx_xneg_seam        = (adj_hx == hx) ? hx : (0.5 * (hx + adj_hx));
            }
            if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
            {
                const double adj_hy = lit->second->get_hy();
                hy_yneg_seam        = (adj_hy == hy) ? hy : (0.5 * (hy + adj_hy));
            }
        }

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; ++i)
        {
            const double dx = (i == 0) ? hx_xneg_seam : hx;
            for (int j = 0; j < ny; ++j)
            {
                const double dy     = (j == 0) ? hy_yneg_seam : hy;
                const double v_left = i == 0 ? v_xneg_buffer[j] : v(i - 1, j);
                const double u_down = j == 0 ? u_yneg_buffer[i] : u(i, j - 1);
                omega(i, j)         = (v(i, j) - v_left) / dx - (u(i, j) - u_down) / dy;
            }
        }
    }
}

void ConcatNSSolver2D::solve()
{
    PhysicsConfig& physics_cfg = PhysicsConfig::Get();

    if (time_scheme == TimeScheme2D::FE && !incremental_pressure)
    {
        // Default FE + non-incremental Chorin projection path (bit-for-bit preserved)
        euler_conv_diff_inner();
        euler_conv_diff_outer();

        // MHD: predictor step finished, before div(u) boundary update
        if (physics_cfg.enable_mhd && mhd_module)
        {
            // The predictor swaps u/v field storage. Rebuild every physical,
            // shared, and diagonal velocity boundary before reconstructing current.
            phys_boundary_update();
            nondiag_shared_boundary_update();
            diag_shared_boundary_update();

            mhd_module->solveElectricPotential();
            mhd_module->updateCurrentDensity();
            mhd_module->applyLorentzForce();
        }

        // Update boundary data for div(u*). The pressure-correction path only reads
        // direct neighbor buffers, so diagonal corner data is not needed here.
        phys_boundary_update();
        nondiag_shared_boundary_update();

        for (int it = 0; it < corr_it; it++)
        {
            // divu
            velocity_div_inner();
            velocity_div_outer();

            // PE
            normalize_pressure();
            p_solver->solve();

            // update buffer for p
            pressure_buffer_update();

            // p grad
            add_pressure_gradient();

            // Refresh physical and non-diagonal shared velocity buffers before the next
            // correction iteration so velocity_div_outer() reads updated velocities.
            if (it + 1 < corr_it)
            {
                phys_boundary_update();
                nondiag_shared_boundary_update();
            }
        }

        // Restore the full shared-boundary state for the next predictor step and for
        // other modules that may read diagonal corner values.
        phys_boundary_update();
        nondiag_shared_boundary_update();
        diag_shared_boundary_update();
        apply_sfd_if_enabled();
        return;
    }

    if (time_scheme == TimeScheme2D::FE)
    {
        // FE + incremental pressure correction
        ensure_p_phys_storage();
        euler_conv_diff_inner();
        euler_conv_diff_outer();
        subtract_physical_pressure_gradient(dt);

        if (physics_cfg.enable_mhd && mhd_module)
        {
            phys_boundary_update();
            nondiag_shared_boundary_update();
            diag_shared_boundary_update();

            mhd_module->solveElectricPotential();
            mhd_module->updateCurrentDensity();
            mhd_module->applyLorentzForce();
        }

        phys_boundary_update();
        nondiag_shared_boundary_update();

        run_incremental_pressure_projection(false);

        phys_boundary_update();
        nondiag_shared_boundary_update();
        diag_shared_boundary_update();
        apply_sfd_if_enabled();
        return;
    }

    // Multi-step path (AB2 or AB3_AB2) with optional incremental pressure correction
    ensure_multistep_storage();
    if (incremental_pressure)
        ensure_p_phys_storage();

    bool use_mhd_force = false;
    if (physics_cfg.enable_mhd && mhd_module)
    {
        mhd_module->solveElectricPotential();
        mhd_module->updateCurrentDensity();
        use_mhd_force = mhd_module->computeLorentzAcceleration(u_temp_field_map, v_temp_field_map);
    }

    double c0 = 1.0, c1 = 0.0, c2 = 0.0, d0 = 1.0, d1 = 0.0;
    compute_multistep_weights(c0, c1, c2, d0, d1);
    multistep_conv_diff_newtonian(c0, c1, c2, d0, d1, use_mhd_force);

    phys_boundary_update();
    nondiag_shared_boundary_update();

    if (incremental_pressure)
    {
        run_incremental_pressure_projection(true);
    }
    else
    {
        for (int it = 0; it < corr_it; it++)
        {
            velocity_div_inner();
            velocity_div_outer();

            normalize_pressure();
            p_solver->solve();

            pressure_buffer_update();
            add_pressure_gradient();

            if (it + 1 < corr_it)
            {
                phys_boundary_update();
                nondiag_shared_boundary_update();
            }
        }
    }

    phys_boundary_update();
    nondiag_shared_boundary_update();
    diag_shared_boundary_update();
    apply_sfd_if_enabled();
}

void ConcatNSSolver2D::euler_conv_diff_inner()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];
        field2& p = *p_field_map[domain];

        field2& u_temp = *u_temp_field_map[domain];
        field2& v_temp = *v_temp_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        // u (interior only; boundaries handled in euler_conv_diff_outer)
        OPENMP_PARALLEL_FOR()
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                double conv_x =
                    u(i + 1, j) * (u(i + 1, j) + 2.0 * u(i, j)) - u(i - 1, j) * (u(i - 1, j) + 2.0 * u(i, j));
                double conv_y = (u(i, j) + u(i, j + 1)) * (v(i - 1, j + 1) + v(i, j + 1)) -
                                (u(i, j - 1) + u(i, j)) * (v(i - 1, j) + v(i, j));
                double diff = (u(i + 1, j) + u(i - 1, j) - 2.0 * u(i, j)) / hx / hx +
                              (u(i, j + 1) + u(i, j - 1) - 2.0 * u(i, j)) / hy / hy;

                u_temp(i, j) = u(i, j) - dt * (0.25 / hx * conv_x + 0.25 / hy * conv_y - nu * diff);
            }
        }

        // v
        OPENMP_PARALLEL_FOR()
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                double conv_x = (v(i, j) + v(i + 1, j)) * (u(i + 1, j - 1) + u(i + 1, j)) -
                                (v(i - 1, j) + v(i, j)) * (u(i, j - 1) + u(i, j));
                double conv_y =
                    v(i, j + 1) * (v(i, j + 1) + 2.0 * v(i, j)) - v(i, j - 1) * (v(i, j - 1) + 2.0 * v(i, j));
                double diff = (v(i + 1, j) + v(i - 1, j) - 2.0 * v(i, j)) / hx / hx +
                              (v(i, j + 1) + v(i, j - 1) - 2.0 * v(i, j)) / hy / hy;

                v_temp(i, j) = v(i, j) - dt * (0.25 / hx * conv_x + 0.25 / hy * conv_y - nu * diff);
            }
        }
    }
}

void ConcatNSSolver2D::euler_conv_diff_outer()
{
    for (auto& domain : domains)
    {
        field2& u      = *u_field_map[domain];
        field2& v      = *v_field_map[domain];
        field2& u_temp = *u_temp_field_map[domain];
        field2& v_temp = *v_temp_field_map[domain];

        double hx = domain->hx;
        double hy = domain->hy;

        double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;
        const bool u_xneg_adjacented =
            u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented;
        const bool v_yneg_adjacented =
            v_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented;

        double hx_xneg_adj = hx;
        double hx_xpos_adj = hx;
        double hy_yneg_adj = hy;
        double hy_ypos_adj = hy;
        if (const auto adj_it = adjacency.find(domain); adj_it != adjacency.end())
        {
            if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                hx_xneg_adj = lit->second->hx;
            if (const auto lit = adj_it->second.find(LocationType::XPositive); lit != adj_it->second.end())
                hx_xpos_adj = lit->second->hx;
            if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                hy_yneg_adj = lit->second->hy;
            if (const auto lit = adj_it->second.find(LocationType::YPositive); lit != adj_it->second.end())
                hy_ypos_adj = lit->second->hy;
        }
        const double hx_xneg_seam = (hx_xneg_adj == hx) ? hx : (0.5 * (hx + hx_xneg_adj));
        const double hx_xpos_seam = (hx_xpos_adj == hx) ? hx : (0.5 * (hx + hx_xpos_adj));
        const double hy_yneg_seam = (hy_yneg_adj == hy) ? hy : (0.5 * (hy + hy_yneg_adj));
        const double hy_ypos_seam = (hy_ypos_adj == hy) ? hy : (0.5 * (hy + hy_ypos_adj));

        int nx = domain->get_nx();
        int ny = domain->get_ny();

        auto bound_cal_u = [&](int i, int j) {
            double u_xneg = i == 0 ? u_xneg_buffer[j] : u(i - 1, j);
            double u_xpos = i == nx - 1 ? u_xpos_buffer[j] : u(i + 1, j);
            double u_yneg = j == 0 ? u_yneg_buffer[i] : u(i, j - 1);
            double u_ypos = j == ny - 1 ? u_ypos_buffer[i] : u(i, j + 1);

            double v_xneg = i == 0 ? v_xneg_buffer[j] : v(i - 1, j);
            double v_ypos = j == ny - 1 ? v_ypos_buffer[i] : v(i, j + 1);

            double v_xneg_ypos = i == 0 ? (j == ny - 1 ? v_xneg_ypos_corner : v_xneg_buffer[j + 1]) :
                                          (j == ny - 1 ? v_ypos_buffer[i - 1] : v(i - 1, j + 1));

            const double hx_cv       = (i == 0 && hx_xneg_adj != hx) ? hx_xneg_seam : hx;
            double       u_conv_x    = u_xpos * (u_xpos + 2.0 * u(i, j)) - u_xneg * (u_xneg + 2.0 * u(i, j));
            const double conv_x_term = 0.25 / hx_cv * u_conv_x;

            double conv_y_term;
            if ((i == 0 && hx_xneg_adj != hx) || (j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double u_top = (j == ny - 1 && hy_ypos_adj != hy) ?
                                         ((hy_ypos_adj * u(i, j) + hy * u_ypos) / (hy + hy_ypos_adj)) :
                                         (0.5 * (u(i, j) + u_ypos));
                const double u_bot = (j == 0 && hy_yneg_adj != hy) ?
                                         ((hy * u_yneg + hy_yneg_adj * u(i, j)) / (hy + hy_yneg_adj)) :
                                         (0.5 * (u_yneg + u(i, j)));
                const double v_top = (i == 0 && hx_xneg_adj != hx) ?
                                         ((hx_xneg_adj * v_xneg_ypos + hx * v_ypos) / (hx + hx_xneg_adj)) :
                                         (0.5 * (v_xneg_ypos + v_ypos));
                const double v_bot = (i == 0 && hx_xneg_adj != hx) ?
                                         ((hx_xneg_adj * v_xneg + hx * v(i, j)) / (hx + hx_xneg_adj)) :
                                         (0.5 * (v_xneg + v(i, j)));
                conv_y_term        = (u_top * v_top - u_bot * v_bot) / hy;
            }
            else
            {
                double u_conv_y = (u(i, j) + u_ypos) * (v_xneg_ypos + v_ypos) - (u_yneg + u(i, j)) * (v_xneg + v(i, j));
                conv_y_term     = 0.25 / hy * u_conv_y;
            }

            const double u_diff_x = (i == 0 && hx_xneg_adj != hx) ?
                                        (((u_xpos - u(i, j)) / hx - (u(i, j) - u_xneg) / hx_xneg_adj) / hx_xneg_seam) :
                                        ((u_xpos + u_xneg - 2.0 * u(i, j)) / hx / hx);
            double u_diff_y;
            if ((j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double dy_top = (j == ny - 1) ? hy_ypos_seam : hy;
                const double dy_bot = (j == 0) ? hy_yneg_seam : hy;
                u_diff_y            = ((u_ypos - u(i, j)) / dy_top - (u(i, j) - u_yneg) / dy_bot) / hy;
            }
            else
            {
                u_diff_y = (u_ypos + u_yneg - 2.0 * u(i, j)) / hy / hy;
            }
            double u_diff = u_diff_x + u_diff_y;

            u_temp(i, j) = u(i, j) - dt * (conv_x_term + conv_y_term - nu * u_diff);
        };

        auto bound_cal_v = [&](int i, int j) {
            double v_xneg = i == 0 ? v_xneg_buffer[j] : v(i - 1, j);
            double v_xpos = i == nx - 1 ? v_xpos_buffer[j] : v(i + 1, j);
            double v_yneg = j == 0 ? v_yneg_buffer[i] : v(i, j - 1);
            double v_ypos = j == ny - 1 ? v_ypos_buffer[i] : v(i, j + 1);

            double u_xpos = i == nx - 1 ? u_xpos_buffer[j] : u(i + 1, j);
            double u_yneg = j == 0 ? u_yneg_buffer[i] : u(i, j - 1);

            double u_xpos_yneg = j == 0 ? (i == nx - 1 ? u_xpos_yneg_corner : u_yneg_buffer[i + 1]) :
                                          (i == nx - 1 ? u_xpos_buffer[j - 1] : u(i + 1, j - 1));

            const double hy_cv = (j == 0 && hy_yneg_adj != hy) ? hy_yneg_seam : hy;
            double       conv_x_term;
            if ((j == 0 && hy_yneg_adj != hy) || (i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double v_right = (i == nx - 1 && hx_xpos_adj != hx) ?
                                           ((hx_xpos_adj * v(i, j) + hx * v_xpos) / (hx + hx_xpos_adj)) :
                                           (0.5 * (v(i, j) + v_xpos));
                const double v_left  = (i == 0 && hx_xneg_adj != hx) ?
                                           ((hx * v_xneg + hx_xneg_adj * v(i, j)) / (hx + hx_xneg_adj)) :
                                           (0.5 * (v_xneg + v(i, j)));
                const double u_right = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * u_xpos_yneg + hy * u_xpos) / (hy + hy_yneg_adj)) :
                                           (0.5 * (u_xpos_yneg + u_xpos));
                const double u_left  = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * u_yneg + hy * u(i, j)) / (hy + hy_yneg_adj)) :
                                           (0.5 * (u_yneg + u(i, j)));
                conv_x_term          = (v_right * u_right - v_left * u_left) / hx;
            }
            else
            {
                double v_conv_x = (v(i, j) + v_xpos) * (u_xpos_yneg + u_xpos) - (v_xneg + v(i, j)) * (u_yneg + u(i, j));
                conv_x_term     = 0.25 / hx * v_conv_x;
            }

            double       v_conv_y    = v_ypos * (v_ypos + 2.0 * v(i, j)) - v_yneg * (v_yneg + 2.0 * v(i, j));
            const double conv_y_term = 0.25 / hy_cv * v_conv_y;

            double v_diff_x;
            if ((i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double dx_right = (i == nx - 1) ? hx_xpos_seam : hx;
                const double dx_left  = (i == 0) ? hx_xneg_seam : hx;
                v_diff_x              = ((v_xpos - v(i, j)) / dx_right - (v(i, j) - v_xneg) / dx_left) / hx;
            }
            else
            {
                v_diff_x = (v_xpos + v_xneg - 2.0 * v(i, j)) / hx / hx;
            }
            const double v_diff_y = (j == 0 && hy_yneg_adj != hy) ?
                                        (((v_ypos - v(i, j)) / hy - (v(i, j) - v_yneg) / hy_yneg_adj) / hy_yneg_seam) :
                                        ((v_ypos + v_yneg - 2.0 * v(i, j)) / hy / hy);
            double v_diff         = v_diff_x + v_diff_y;

            v_temp(i, j) = v(i, j) - dt * (conv_x_term + conv_y_term - nu * v_diff);
        };

        // XNegative
        for (int j = 0; j < ny; j++)
        {
            if (u_xneg_adjacented)
                bound_cal_u(0, j);
            bound_cal_v(0, j);
        }

        // XPositive
        for (int j = 0; j < ny; j++)
        {
            bound_cal_u(nx - 1, j);
            bound_cal_v(nx - 1, j);
        }

        // YNegative
        for (int i = 0; i < nx; i++)
        {
            bound_cal_u(i, 0);
            if (v_yneg_adjacented)
                bound_cal_v(i, 0);
        }

        // YPositive
        for (int i = 0; i < nx; i++)
        {
            bound_cal_u(i, ny - 1);
            bound_cal_v(i, ny - 1);
        }

        // Swap data pointers: u <-> u_temp, v <-> v_temp
        swap_field_data(u, u_temp);
        swap_field_data(v, v_temp);
    }
}

void ConcatNSSolver2D::multistep_conv_diff_newtonian(
    double c0, double c1, double c2, double d0, double d1, bool use_mhd)
{
    const bool is_ab3 = (time_scheme == TimeScheme2D::AB3_AB2);
    const bool has_h1 = (time_history_count >= 1);
    const bool has_h2 = (is_ab3 && time_history_count >= 2);
    const bool use_p  = incremental_pressure;
    const int  p1     = is_ab3 ? conv_slot_p1 : 0;
    const int  p2     = is_ab3 ? (1 - conv_slot_p1) : 0;

    for (auto* domain : domains)
    {
        field2& u      = *u_field_map.at(domain);
        field2& v      = *v_field_map.at(domain);
        field2& u_temp = *u_temp_field_map.at(domain);
        field2& v_temp = *v_temp_field_map.at(domain);

        const int nx = u.get_nx();
        const int ny = u.get_ny();
        if (nx < 2 || ny < 2)
            throw std::runtime_error("ConcatNSSolver2D::multistep_conv_diff_newtonian: domain grid must be at least 2x2");

        const double hx         = domain->hx;
        const double hy         = domain->hy;
        const double inv_hx     = 1.0 / hx;
        const double inv_hy     = 1.0 / hy;
        const double inv_hx2    = inv_hx * inv_hx;
        const double inv_hy2    = inv_hy * inv_hy;
        const double qtr_inv_hx = 0.25 * inv_hx;
        const double qtr_inv_hy = 0.25 * inv_hy;

        const size_t  ny_sz      = static_cast<size_t>(ny);
        const size_t  row_stride = ny_sz * 3u;
        const size_t  off_p1     = static_cast<size_t>(p1) * ny_sz;
        const size_t  off_p2     = static_cast<size_t>(p2) * ny_sz;
        const size_t  off_d      = 2u * ny_sz;
        double*       hu_base    = hist_u_map.at(domain).data();
        double*       hv_base    = hist_v_map.at(domain).data();
        const field2* p_mid      = use_p ? p_phys_mid_map.at(domain).get() : nullptr;

        const bool u_xneg_adjacented =
            u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented;
        const bool v_yneg_adjacented =
            v_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented;

        const double* p_mid_xneg_buf =
            (use_p && u_xneg_adjacented) ? p_phys_mid_buffer_map.at(domain).at(LocationType::XNegative).data() : nullptr;
        const double* p_mid_yneg_buf =
            (use_p && v_yneg_adjacented) ? p_phys_mid_buffer_map.at(domain).at(LocationType::YNegative).data() : nullptr;
        double hx_xneg_adj = hx;
        double hx_xpos_adj = hx;
        double hy_yneg_adj = hy;
        double hy_ypos_adj = hy;
        if (const auto adj_it = adjacency.find(domain); adj_it != adjacency.end())
        {
            if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                hx_xneg_adj = lit->second->hx;
            if (const auto lit = adj_it->second.find(LocationType::XPositive); lit != adj_it->second.end())
                hx_xpos_adj = lit->second->hx;
            if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                hy_yneg_adj = lit->second->hy;
            if (const auto lit = adj_it->second.find(LocationType::YPositive); lit != adj_it->second.end())
                hy_ypos_adj = lit->second->hy;
        }
        const double hx_xneg_seam     = (hx_xneg_adj == hx) ? hx : (0.5 * (hx + hx_xneg_adj));
        const double hx_xpos_seam     = (hx_xpos_adj == hx) ? hx : (0.5 * (hx + hx_xpos_adj));
        const double hy_yneg_seam     = (hy_yneg_adj == hy) ? hy : (0.5 * (hy + hy_yneg_adj));
        const double hy_ypos_seam     = (hy_ypos_adj == hy) ? hy : (0.5 * (hy + hy_ypos_adj));
        const double inv_hx_xneg_seam = (hx_xneg_adj == hx) ? inv_hx : (1.0 / hx_xneg_seam);
        const double inv_hy_yneg_seam = (hy_yneg_adj == hy) ? inv_hy : (1.0 / hy_yneg_seam);

        // 1. Interior u and v (row-packed SoA history)
        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 1; i < nx - 1; ++i)
        {
            double*       hu_row = hu_base + static_cast<size_t>(i) * row_stride;
            const double* cu1    = hu_row + off_p1;
            double*       cu2    = hu_row + off_p2;
            double*       du1    = hu_row + off_d;
            for (int j = 1; j < ny - 1; ++j)
            {
                const double u_ij = u(i, j);
                const double conv_x =
                    u(i + 1, j) * (u(i + 1, j) + 2.0 * u_ij) - u(i - 1, j) * (u(i - 1, j) + 2.0 * u_ij);
                const double conv_y = (u_ij + u(i, j + 1)) * (v(i - 1, j + 1) + v(i, j + 1)) -
                                      (u(i, j - 1) + u_ij) * (v(i - 1, j) + v(i, j));
                const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                const double diff_visc =
                    nu * ((u(i + 1, j) + u(i - 1, j) - 2.0 * u_ij) * inv_hx2 +
                          (u(i, j + 1) + u(i, j - 1) - 2.0 * u_ij) * inv_hy2);
                const double diff_now = diff_visc + (use_mhd ? u_temp(i, j) : 0.0);

                double rhs = c0 * conv_now + d0 * diff_now;
                if (has_h1)
                    rhs += c1 * cu1[j] + d1 * du1[j];
                if (has_h2)
                    rhs += c2 * cu2[j];
                if (use_p)
                    rhs -= ((*p_mid)(i, j) - (*p_mid)(i - 1, j)) * inv_hx;

                cu2[j]       = conv_now;
                du1[j]       = diff_now;
                u_temp(i, j) = u_ij + dt * rhs;
            }

            double*       hv_row = hv_base + static_cast<size_t>(i) * row_stride;
            const double* cv1    = hv_row + off_p1;
            double*       cv2    = hv_row + off_p2;
            double*       dv1    = hv_row + off_d;
            for (int j = 1; j < ny - 1; ++j)
            {
                const double v_ij   = v(i, j);
                const double conv_x = (v_ij + v(i + 1, j)) * (u(i + 1, j - 1) + u(i + 1, j)) -
                                      (v(i - 1, j) + v_ij) * (u(i, j - 1) + u(i, j));
                const double conv_y =
                    v(i, j + 1) * (v(i, j + 1) + 2.0 * v_ij) - v(i, j - 1) * (v(i, j - 1) + 2.0 * v_ij);
                const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                const double diff_visc =
                    nu * ((v(i + 1, j) + v(i - 1, j) - 2.0 * v_ij) * inv_hx2 +
                          (v(i, j + 1) + v(i, j - 1) - 2.0 * v_ij) * inv_hy2);
                const double diff_now = diff_visc + (use_mhd ? v_temp(i, j) : 0.0);

                double rhs = c0 * conv_now + d0 * diff_now;
                if (has_h1)
                    rhs += c1 * cv1[j] + d1 * dv1[j];
                if (has_h2)
                    rhs += c2 * cv2[j];
                if (use_p)
                    rhs -= ((*p_mid)(i, j) - (*p_mid)(i, j - 1)) * inv_hy;

                cv2[j]       = conv_now;
                dv1[j]       = diff_now;
                v_temp(i, j) = v_ij + dt * rhs;
            }
        }

        // 2. Outer boundary faces (each face visited exactly once)
        const double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        const double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        const double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        const double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        const double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        const double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        const double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        const double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;

        auto bound_cal_u = [&](int i, int j) {
            const double u_ij   = u(i, j);
            const double u_xneg = i == 0 ? u_xneg_buffer[j] : u(i - 1, j);
            const double u_xpos = i == nx - 1 ? u_xpos_buffer[j] : u(i + 1, j);
            const double u_yneg = j == 0 ? u_yneg_buffer[i] : u(i, j - 1);
            const double u_ypos = j == ny - 1 ? u_ypos_buffer[i] : u(i, j + 1);

            const double v_xneg = i == 0 ? v_xneg_buffer[j] : v(i - 1, j);
            const double v_ypos = j == ny - 1 ? v_ypos_buffer[i] : v(i, j + 1);

            const double v_xneg_ypos = i == 0 ? (j == ny - 1 ? v_xneg_ypos_corner : v_xneg_buffer[j + 1]) :
                                                (j == ny - 1 ? v_ypos_buffer[i - 1] : v(i - 1, j + 1));

            const double u_conv_x    = u_xpos * (u_xpos + 2.0 * u_ij) - u_xneg * (u_xneg + 2.0 * u_ij);
            const double conv_x_term = (i == 0 && hx_xneg_adj != hx) ? (0.25 * inv_hx_xneg_seam * u_conv_x) :
                                                                       (qtr_inv_hx * u_conv_x);
            double       conv_y_term;
            if ((i == 0 && hx_xneg_adj != hx) || (j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double u_top = (j == ny - 1 && hy_ypos_adj != hy) ?
                                         ((hy_ypos_adj * u_ij + hy * u_ypos) / (hy + hy_ypos_adj)) :
                                         (0.5 * (u_ij + u_ypos));
                const double u_bot = (j == 0 && hy_yneg_adj != hy) ?
                                         ((hy * u_yneg + hy_yneg_adj * u_ij) / (hy + hy_yneg_adj)) :
                                         (0.5 * (u_yneg + u_ij));
                const double v_top = (i == 0 && hx_xneg_adj != hx) ?
                                         ((hx_xneg_adj * v_xneg_ypos + hx * v_ypos) / (hx + hx_xneg_adj)) :
                                         (0.5 * (v_xneg_ypos + v_ypos));
                const double v_bot = (i == 0 && hx_xneg_adj != hx) ?
                                         ((hx_xneg_adj * v_xneg + hx * v(i, j)) / (hx + hx_xneg_adj)) :
                                         (0.5 * (v_xneg + v(i, j)));
                conv_y_term        = (u_top * v_top - u_bot * v_bot) * inv_hy;
            }
            else
            {
                const double u_conv_y = (u_ij + u_ypos) * (v_xneg_ypos + v_ypos) - (u_yneg + u_ij) * (v_xneg + v(i, j));
                conv_y_term           = qtr_inv_hy * u_conv_y;
            }
            const double conv_now = -(conv_x_term + conv_y_term);

            const double u_diff_x = (i == 0 && hx_xneg_adj != hx) ?
                                        (((u_xpos - u_ij) * inv_hx - (u_ij - u_xneg) / hx_xneg_adj) * inv_hx_xneg_seam) :
                                        ((u_xpos + u_xneg - 2.0 * u_ij) * inv_hx2);
            double u_diff_y;
            if ((j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double dy_top = (j == ny - 1) ? hy_ypos_seam : hy;
                const double dy_bot = (j == 0) ? hy_yneg_seam : hy;
                u_diff_y            = ((u_ypos - u_ij) / dy_top - (u_ij - u_yneg) / dy_bot) * inv_hy;
            }
            else
            {
                u_diff_y = (u_ypos + u_yneg - 2.0 * u_ij) * inv_hy2;
            }
            const double diff_visc = nu * (u_diff_x + u_diff_y);
            const double diff_now  = diff_visc + (use_mhd ? u_temp(i, j) : 0.0);

            double* hu_row = hu_base + static_cast<size_t>(i) * row_stride;
            double  rhs    = c0 * conv_now + d0 * diff_now;
            if (has_h1)
                rhs += c1 * hu_row[off_p1 + static_cast<size_t>(j)] + d1 * hu_row[off_d + static_cast<size_t>(j)];
            if (has_h2)
                rhs += c2 * hu_row[off_p2 + static_cast<size_t>(j)];
            if (use_p)
            {
                const double p_left = (i == 0) ? p_mid_xneg_buf[j] : (*p_mid)(i - 1, j);
                rhs -= ((*p_mid)(i, j) - p_left) * ((i == 0) ? inv_hx_xneg_seam : inv_hx);
            }

            hu_row[off_p2 + static_cast<size_t>(j)] = conv_now;
            hu_row[off_d + static_cast<size_t>(j)]  = diff_now;
            u_temp(i, j)                            = u_ij + dt * rhs;
        };

        auto bound_cal_v = [&](int i, int j) {
            const double v_ij   = v(i, j);
            const double v_xneg = i == 0 ? v_xneg_buffer[j] : v(i - 1, j);
            const double v_xpos = i == nx - 1 ? v_xpos_buffer[j] : v(i + 1, j);
            const double v_yneg = j == 0 ? v_yneg_buffer[i] : v(i, j - 1);
            const double v_ypos = j == ny - 1 ? v_ypos_buffer[i] : v(i, j + 1);

            const double u_xpos = i == nx - 1 ? u_xpos_buffer[j] : u(i + 1, j);
            const double u_yneg = j == 0 ? u_yneg_buffer[i] : u(i, j - 1);

            const double u_xpos_yneg = j == 0 ? (i == nx - 1 ? u_xpos_yneg_corner : u_yneg_buffer[i + 1]) :
                                                (i == nx - 1 ? u_xpos_buffer[j - 1] : u(i + 1, j - 1));

            double conv_x_term;
            if ((j == 0 && hy_yneg_adj != hy) || (i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double v_right = (i == nx - 1 && hx_xpos_adj != hx) ?
                                           ((hx_xpos_adj * v_ij + hx * v_xpos) / (hx + hx_xpos_adj)) :
                                           (0.5 * (v_ij + v_xpos));
                const double v_left  = (i == 0 && hx_xneg_adj != hx) ?
                                           ((hx * v_xneg + hx_xneg_adj * v_ij) / (hx + hx_xneg_adj)) :
                                           (0.5 * (v_xneg + v_ij));
                const double u_right = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * u_xpos_yneg + hy * u_xpos) / (hy + hy_yneg_adj)) :
                                           (0.5 * (u_xpos_yneg + u_xpos));
                const double u_left  = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * u_yneg + hy * u(i, j)) / (hy + hy_yneg_adj)) :
                                           (0.5 * (u_yneg + u(i, j)));
                conv_x_term          = (v_right * u_right - v_left * u_left) * inv_hx;
            }
            else
            {
                const double v_conv_x = (v_ij + v_xpos) * (u_xpos_yneg + u_xpos) - (v_xneg + v_ij) * (u_yneg + u(i, j));
                conv_x_term           = qtr_inv_hx * v_conv_x;
            }
            const double v_conv_y    = v_ypos * (v_ypos + 2.0 * v_ij) - v_yneg * (v_yneg + 2.0 * v_ij);
            const double conv_y_term = (j == 0 && hy_yneg_adj != hy) ? (0.25 * inv_hy_yneg_seam * v_conv_y) :
                                                                       (qtr_inv_hy * v_conv_y);
            const double conv_now    = -(conv_x_term + conv_y_term);

            double v_diff_x;
            if ((i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double dx_right = (i == nx - 1) ? hx_xpos_seam : hx;
                const double dx_left  = (i == 0) ? hx_xneg_seam : hx;
                v_diff_x              = ((v_xpos - v_ij) / dx_right - (v_ij - v_xneg) / dx_left) * inv_hx;
            }
            else
            {
                v_diff_x = (v_xpos + v_xneg - 2.0 * v_ij) * inv_hx2;
            }
            const double v_diff_y = (j == 0 && hy_yneg_adj != hy) ?
                                        (((v_ypos - v_ij) * inv_hy - (v_ij - v_yneg) / hy_yneg_adj) * inv_hy_yneg_seam) :
                                        ((v_ypos + v_yneg - 2.0 * v_ij) * inv_hy2);
            const double diff_visc = nu * (v_diff_x + v_diff_y);
            const double diff_now  = diff_visc + (use_mhd ? v_temp(i, j) : 0.0);

            double* hv_row = hv_base + static_cast<size_t>(i) * row_stride;
            double  rhs    = c0 * conv_now + d0 * diff_now;
            if (has_h1)
                rhs += c1 * hv_row[off_p1 + static_cast<size_t>(j)] + d1 * hv_row[off_d + static_cast<size_t>(j)];
            if (has_h2)
                rhs += c2 * hv_row[off_p2 + static_cast<size_t>(j)];
            if (use_p)
            {
                const double p_down = (j == 0) ? p_mid_yneg_buf[i] : (*p_mid)(i, j - 1);
                rhs -= ((*p_mid)(i, j) - p_down) * ((j == 0) ? inv_hy_yneg_seam : inv_hy);
            }

            hv_row[off_p2 + static_cast<size_t>(j)] = conv_now;
            hv_row[off_d + static_cast<size_t>(j)]  = diff_now;
            v_temp(i, j)                            = v_ij + dt * rhs;
        };

        if (u_xneg_adjacented)
        {
            for (int j = 0; j < ny; ++j)
                bound_cal_u(0, j);
        }
        else
        {
            for (int j = 0; j < ny; ++j)
                u_temp(0, j) = u(0, j);
        }
        for (int j = 0; j < ny; ++j)
            bound_cal_u(nx - 1, j);
        for (int i = 1; i < nx - 1; ++i)
        {
            bound_cal_u(i, 0);
            bound_cal_u(i, ny - 1);
        }

        if (v_yneg_adjacented)
        {
            for (int i = 0; i < nx; ++i)
                bound_cal_v(i, 0);
        }
        else
        {
            for (int i = 0; i < nx; ++i)
                v_temp(i, 0) = v(i, 0);
        }
        for (int i = 0; i < nx; ++i)
            bound_cal_v(i, ny - 1);
        for (int j = 1; j < ny - 1; ++j)
        {
            bound_cal_v(0, j);
            bound_cal_v(nx - 1, j);
        }

        swap_field_data(u, u_temp);
        swap_field_data(v, v_temp);
    }

    if (is_ab3)
        conv_slot_p1 = p2;
    dt_prev2           = dt_prev1;
    dt_prev1           = dt;
    time_history_count = std::min(time_history_count + 1, 2);
}
