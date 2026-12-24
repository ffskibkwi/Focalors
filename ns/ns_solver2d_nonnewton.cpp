#include "boundary_2d_utils.h"
#include "mhd_module_2d_mac.h"
#include "ns_solver2d.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

/** @brief Minimum shear rate threshold to prevent singularity in power-law model */
constexpr double GAMMA_DOT_MIN = 1.0e-4;
/** @brief Default under-relaxation factor for viscosity update (0, 1], smaller means stronger damping */
constexpr double DEFAULT_VISCOSITY_RELAX_ALPHA = 1.0;
/** @brief Spatial smoothing weights for viscosity field */
constexpr double VISCOSITY_SMOOTH_CENTER_WEIGHT   = 0.8;
constexpr double VISCOSITY_SMOOTH_NEIGHBOR_WEIGHT = 0.05;
/** @brief Disable spatial smoothing temporarily to isolate the remaining oscillation source. */
constexpr bool VISCOSITY_ENABLE_SPATIAL_SMOOTHING = false;

namespace
{
    using SharedNodeKey  = std::pair<long long, long long>;
    using CornerFieldMap = std::unordered_map<Domain2DUniform*, field2*>;
    using AdjacencyMap   = std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>>;
    using BufferMap2D    = std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>>;

    struct SharedCornerFieldEntry
    {
        double*          value_ptr      = nullptr;
        Domain2DUniform* domain         = nullptr;
        int              i              = 0;
        int              j              = 0;
        bool             is_computed    = true;
        int              adj_edge_count = 0;
    };

    Domain2DUniform* get_adjacent_domain(const AdjacencyMap& adjacency, Domain2DUniform* domain, LocationType loc)
    {
        if (domain == nullptr)
            return nullptr;
        const auto dom_it = adjacency.find(domain);
        if (dom_it == adjacency.end())
            return nullptr;
        const auto loc_it = dom_it->second.find(loc);
        return (loc_it != dom_it->second.end()) ? loc_it->second : nullptr;
    }

    PDEBoundaryType get_boundary_type_or_null(const Variable2D* var, Domain2DUniform* domain, LocationType loc)
    {
        const auto dom_it = var->boundary_type_map.find(domain);
        if (dom_it == var->boundary_type_map.end())
            return PDEBoundaryType::Null;
        const auto loc_it = dom_it->second.find(loc);
        return (loc_it != dom_it->second.end()) ? loc_it->second : PDEBoundaryType::Null;
    }

    double centered_derivative_3pt(double val_neg, double val_ctr, double val_pos, double h_neg, double h_pos)
    {
        if (std::abs(h_neg - h_pos) <= 1.0e-14 * std::max(h_neg, h_pos))
            return (val_pos - val_neg) / (2.0 * h_neg);

        const double h_neg_sq = h_neg * h_neg;
        const double h_pos_sq = h_pos * h_pos;
        return (h_neg_sq * val_pos + (h_pos_sq - h_neg_sq) * val_ctr - h_pos_sq * val_neg) /
               (h_neg * h_pos * (h_neg + h_pos));
    }

    struct SharedNodeKeyHash
    {
        std::size_t operator()(const SharedNodeKey& key) const
        {
            const std::size_t x_hash = std::hash<long long> {}(key.first);
            const std::size_t y_hash = std::hash<long long> {}(key.second);
            return x_hash ^ (y_hash << 1);
        }
    };

    /**
     * @brief Average duplicated corner-field values on all shared interfaces.
     */
    void shared_corner_field_average_update(
        const std::vector<Domain2DUniform*>& domains,
        const CornerFieldMap&                corner_field_map,
        const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, PDEBoundaryType>>&
            boundary_type_map)
    {
        if (domains.empty())
            return;

        double h_scale = std::numeric_limits<double>::infinity();
        for (auto* domain : domains)
            h_scale = std::min(h_scale, std::min(domain->get_hx(), domain->get_hy()));
        if (!(h_scale > 0.0) || !std::isfinite(h_scale))
            throw std::runtime_error("shared_corner_field_average_update: invalid domain grid spacing");

        // Quantize physical corner coordinates on a sub-cell grid so duplicated corner nodes
        // along shared seams match even when adjacent domains have different hx or hy.
        const double inv_coord_quantum = 65536.0 / h_scale;

        std::unordered_map<SharedNodeKey, std::vector<SharedCornerFieldEntry>, SharedNodeKeyHash> shared_node_map;

        for (auto& domain : domains)
        {
            field2& field = *corner_field_map.at(domain);

            int nx = domain->get_nx();
            int ny = domain->get_ny();

            const double offset_x = domain->get_offset_x();
            const double offset_y = domain->get_offset_y();
            const double hx       = domain->get_hx();
            const double hy       = domain->get_hy();

            std::vector<char> local_node_mark((nx + 1) * (ny + 1), 0);

            const auto& bound_type_map = boundary_type_map.at(domain);

            auto is_adjacented_boundary = [&](LocationType loc) {
                const auto type_it = bound_type_map.find(loc);
                return type_it != bound_type_map.end() && type_it->second == PDEBoundaryType::Adjacented;
            };

            const bool has_xneg_adj = is_adjacented_boundary(LocationType::XNegative);
            const bool has_xpos_adj = is_adjacented_boundary(LocationType::XPositive);
            const bool has_yneg_adj = is_adjacented_boundary(LocationType::YNegative);
            const bool has_ypos_adj = is_adjacented_boundary(LocationType::YPositive);

            auto add_shared_node = [&](int i, int j) {
                const int flat_idx = i * (ny + 1) + j;
                if (local_node_mark[flat_idx] != 0)
                    return;

                local_node_mark[flat_idx] = 1;
                const bool is_computed    = !(i == nx && j == ny) || (has_xpos_adj && has_ypos_adj);
                const int  adj_edge_count = (i == 0 && has_xneg_adj ? 1 : 0) + (i == nx && has_xpos_adj ? 1 : 0) +
                                            (j == 0 && has_yneg_adj ? 1 : 0) + (j == ny && has_ypos_adj ? 1 : 0);
                const double    phys_x = offset_x + static_cast<double>(i) * hx;
                const double    phys_y = offset_y + static_cast<double>(j) * hy;
                const long long key_x  = static_cast<long long>(std::llround(phys_x * inv_coord_quantum));
                const long long key_y  = static_cast<long long>(std::llround(phys_y * inv_coord_quantum));
                shared_node_map[{key_x, key_y}].push_back(
                    {field.get_ptr(i, j), domain, i, j, is_computed, adj_edge_count});
            };

            if (has_xneg_adj)
                for (int j = 0; j <= ny; j++)
                    add_shared_node(0, j);

            if (has_xpos_adj)
                for (int j = 0; j <= ny; j++)
                    add_shared_node(nx, j);

            if (has_yneg_adj)
                for (int i = 0; i <= nx; i++)
                    add_shared_node(i, 0);

            if (has_ypos_adj)
                for (int i = 0; i <= nx; i++)
                    add_shared_node(i, ny);
        }

        for (auto& entry : shared_node_map)
        {
            auto& node_values = entry.second;

            if (node_values.size() < 2)
                continue;

            int max_adj_edges = -1;
            for (const auto& node_value : node_values)
            {
                if (!node_value.is_computed)
                    continue;
                max_adj_edges = std::max(max_adj_edges, node_value.adj_edge_count);
            }

            if (max_adj_edges < 0)
            {
                throw std::runtime_error("shared_corner_field_average_update: shared corner node has no computed "
                                         "subdomain value");
            }

            double avg_val     = 0.0;
            int    valid_count = 0;
            for (const auto& node_value : node_values)
            {
                if (!node_value.is_computed || node_value.adj_edge_count != max_adj_edges)
                    continue;
                avg_val += *node_value.value_ptr;
                ++valid_count;
            }

            avg_val /= static_cast<double>(valid_count);

            for (const auto& node_value : node_values)
                *node_value.value_ptr = avg_val;
        }
    }

    inline double calc_viscosity_by_model(double gamma_dot, const PhysicsConfig& physics_cfg)
    {
        double mu_val    = physics_cfg.nu;
        double gamma_use = gamma_dot;

        // Recover physical shear rate only for dimensionless viscosity mode.
        if (physics_cfg.use_dimensionless_viscosity)
            gamma_use *= physics_cfg.gamma_ref;

        if (physics_cfg.model_type == 1) // Power Law
        {
            if (physics_cfg.n < 1.0)
                gamma_use = std::max(gamma_use, GAMMA_DOT_MIN); // protect against zero when exponent negative

            mu_val = physics_cfg.k * std::pow(gamma_use, physics_cfg.n - 1.0);

            // Enforce limits
            mu_val = std::max(physics_cfg.mu_min, std::min(mu_val, physics_cfg.mu_max));
        }
        else if (physics_cfg.model_type == 2) // Carreau
        {
            const double x       = physics_cfg.lambda * gamma_use;
            const double x_pow_a = (physics_cfg.a == 2.0) ? (x * x) : std::pow(x, physics_cfg.a);
            mu_val               = physics_cfg.mu_inf +
                     (physics_cfg.mu_0 - physics_cfg.mu_inf) *
                         std::pow(1.0 + x_pow_a, (physics_cfg.n - 1.0) / physics_cfg.a);

            // Enforce limits
            mu_val = std::max(physics_cfg.mu_min, std::min(mu_val, physics_cfg.mu_max));
        }
        else if (physics_cfg.model_type == 3) // Casson
        {
            const double gamma_safe = std::max(gamma_use, GAMMA_DOT_MIN);
            const double sqrt_mu    = std::sqrt(std::max(physics_cfg.casson_mu, 0.0));
            const double sqrt_term  = std::sqrt(std::max(physics_cfg.casson_tau0, 0.0) / gamma_safe);
            mu_val                  = (sqrt_mu + sqrt_term) * (sqrt_mu + sqrt_term);

            // Enforce limits
            mu_val = std::max(physics_cfg.mu_min, std::min(mu_val, physics_cfg.mu_max));
        }

        if (physics_cfg.use_dimensionless_viscosity)
        {
            mu_val *= 1.0 / (physics_cfg.mu_ref * physics_cfg.Re);
        }

        return mu_val;
    }

    inline void ab3_ab2_ipc_u_row(int j_begin,
                                  int j_end,
                                  double c0,
                                  double c1,
                                  double c2,
                                  double d0,
                                  double d1,
                                  double dt,
                                  double inv_hx,
                                  double inv_hy,
                                  double qtr_inv_hx,
                                  double qtr_inv_hy,
                                  bool   use_bz0_inline,
                                  double bz0_coef,
                                  const double* __restrict__ u_im,
                                  const double* __restrict__ u_i,
                                  const double* __restrict__ u_ip,
                                  const double* __restrict__ v_im,
                                  const double* __restrict__ v_i,
                                  const double* __restrict__ mu_im,
                                  const double* __restrict__ mu_i,
                                  const double* __restrict__ mu_ip,
                                  const double* __restrict__ pm_im,
                                  const double* __restrict__ pm_i,
                                  const double* __restrict__ cu1,
                                  double* __restrict__ cu2,
                                  double* __restrict__ du1,
                                  double* __restrict__ ut_i)
    {
        const double half_inv_hx2 = 0.5 * inv_hx * inv_hx;
        if (use_bz0_inline)
        {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
            for (int j = j_begin; j < j_end; ++j)
            {
                const double u_ij = u_i[j];
                const double u_xm = u_im[j];
                const double u_xp = u_ip[j];
                const double u_ym = u_i[j - 1];
                const double u_yp = u_i[j + 1];
                const double v_lm = v_im[j];
                const double v_cm = v_i[j];
                const double v_lp = v_im[j + 1];
                const double v_cp = v_i[j + 1];

                const double conv_x   = u_xp * (u_xp + 2.0 * u_ij) - u_xm * (u_xm + 2.0 * u_ij);
                const double conv_y   = (u_ij + u_yp) * (v_lp + v_cp) - (u_ym + u_ij) * (v_lm + v_cm);
                const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                const double mu_ij   = mu_i[j];
                const double mu_ijp1 = mu_i[j + 1];
                const double txx_cur = (mu_ij + mu_ip[j] + mu_ijp1 + mu_ip[j + 1]) * (u_xp - u_ij);
                const double txx_prv = (mu_im[j] + mu_ij + mu_im[j + 1] + mu_ijp1) * (u_ij - u_xm);
                const double txy_bot = mu_ij * ((u_ij - u_ym) * inv_hy + (v_cm - v_lm) * inv_hx);
                const double txy_top = mu_ijp1 * ((u_yp - u_ij) * inv_hy + (v_cp - v_lp) * inv_hx);
                const double diff_now = (txx_cur - txx_prv) * half_inv_hx2 + (txy_top - txy_bot) * inv_hy +
                                        bz0_coef * (u_xm + 2.0 * u_ij + u_xp);

                const double rhs = c0 * conv_now + c1 * cu1[j] + c2 * cu2[j] + d0 * diff_now + d1 * du1[j] -
                                   (pm_i[j] - pm_im[j]) * inv_hx;
                cu2[j]  = conv_now;
                du1[j]  = diff_now;
                ut_i[j] = u_ij + dt * rhs;
            }
        }
        else
        {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
            for (int j = j_begin; j < j_end; ++j)
            {
                const double u_ij = u_i[j];
                const double u_xm = u_im[j];
                const double u_xp = u_ip[j];
                const double u_ym = u_i[j - 1];
                const double u_yp = u_i[j + 1];
                const double v_lm = v_im[j];
                const double v_cm = v_i[j];
                const double v_lp = v_im[j + 1];
                const double v_cp = v_i[j + 1];

                const double conv_x   = u_xp * (u_xp + 2.0 * u_ij) - u_xm * (u_xm + 2.0 * u_ij);
                const double conv_y   = (u_ij + u_yp) * (v_lp + v_cp) - (u_ym + u_ij) * (v_lm + v_cm);
                const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                const double mu_ij    = mu_i[j];
                const double mu_ijp1  = mu_i[j + 1];
                const double txx_cur  = (mu_ij + mu_ip[j] + mu_ijp1 + mu_ip[j + 1]) * (u_xp - u_ij);
                const double txx_prv  = (mu_im[j] + mu_ij + mu_im[j + 1] + mu_ijp1) * (u_ij - u_xm);
                const double txy_bot  = mu_ij * ((u_ij - u_ym) * inv_hy + (v_cm - v_lm) * inv_hx);
                const double txy_top  = mu_ijp1 * ((u_yp - u_ij) * inv_hy + (v_cp - v_lp) * inv_hx);
                const double diff_now = (txx_cur - txx_prv) * half_inv_hx2 + (txy_top - txy_bot) * inv_hy;

                const double rhs = c0 * conv_now + c1 * cu1[j] + c2 * cu2[j] + d0 * diff_now + d1 * du1[j] -
                                   (pm_i[j] - pm_im[j]) * inv_hx;
                cu2[j]  = conv_now;
                du1[j]  = diff_now;
                ut_i[j] = u_ij + dt * rhs;
            }
        }
    }

    inline void ab3_ab2_ipc_v_row(int j_begin,
                                  int j_end,
                                  double c0,
                                  double c1,
                                  double c2,
                                  double d0,
                                  double d1,
                                  double dt,
                                  double inv_hx,
                                  double inv_hy,
                                  double qtr_inv_hx,
                                  double qtr_inv_hy,
                                  bool   use_bz0_inline,
                                  double bz0_coef,
                                  const double* __restrict__ v_im,
                                  const double* __restrict__ v_i,
                                  const double* __restrict__ v_ip,
                                  const double* __restrict__ u_i,
                                  const double* __restrict__ u_ip,
                                  const double* __restrict__ mu_i,
                                  const double* __restrict__ mu_ip,
                                  const double* __restrict__ pm_i,
                                  const double* __restrict__ cv1,
                                  double* __restrict__ cv2,
                                  double* __restrict__ dv1,
                                  double* __restrict__ vt_i)
    {
        const double half_inv_hy2 = 0.5 * inv_hy * inv_hy;
        if (use_bz0_inline)
        {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
            for (int j = j_begin; j < j_end; ++j)
            {
                const double v_ij = v_i[j];
                const double v_xm = v_im[j];
                const double v_xp = v_ip[j];
                const double v_ym = v_i[j - 1];
                const double v_yp = v_i[j + 1];
                const double u_lb = u_i[j - 1];
                const double u_lt = u_i[j];
                const double u_rb = u_ip[j - 1];
                const double u_rt = u_ip[j];

                const double conv_x   = (v_ij + v_xp) * (u_rb + u_rt) - (v_xm + v_ij) * (u_lb + u_lt);
                const double conv_y   = v_yp * (v_yp + 2.0 * v_ij) - v_ym * (v_ym + 2.0 * v_ij);
                const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                const double mu_ij    = mu_i[j];
                const double mu_ipj   = mu_ip[j];
                const double txy_lft  = mu_ij * ((u_lt - u_lb) * inv_hy + (v_ij - v_xm) * inv_hx);
                const double txy_rgt  = mu_ipj * ((u_rt - u_rb) * inv_hy + (v_xp - v_ij) * inv_hx);
                const double tyy_cur  = (mu_ij + mu_ipj + mu_i[j + 1] + mu_ip[j + 1]) * (v_yp - v_ij);
                const double tyy_prv  = (mu_i[j - 1] + mu_ip[j - 1] + mu_ij + mu_ipj) * (v_ij - v_ym);
                const double diff_now = (txy_rgt - txy_lft) * inv_hx + (tyy_cur - tyy_prv) * half_inv_hy2 +
                                        bz0_coef * (v_ym + 2.0 * v_ij + v_yp);

                const double rhs = c0 * conv_now + c1 * cv1[j] + c2 * cv2[j] + d0 * diff_now + d1 * dv1[j] -
                                   (pm_i[j] - pm_i[j - 1]) * inv_hy;
                cv2[j]  = conv_now;
                dv1[j]  = diff_now;
                vt_i[j] = v_ij + dt * rhs;
            }
        }
        else
        {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC ivdep
#endif
            for (int j = j_begin; j < j_end; ++j)
            {
                const double v_ij = v_i[j];
                const double v_xm = v_im[j];
                const double v_xp = v_ip[j];
                const double v_ym = v_i[j - 1];
                const double v_yp = v_i[j + 1];
                const double u_lb = u_i[j - 1];
                const double u_lt = u_i[j];
                const double u_rb = u_ip[j - 1];
                const double u_rt = u_ip[j];

                const double conv_x   = (v_ij + v_xp) * (u_rb + u_rt) - (v_xm + v_ij) * (u_lb + u_lt);
                const double conv_y   = v_yp * (v_yp + 2.0 * v_ij) - v_ym * (v_ym + 2.0 * v_ij);
                const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                const double mu_ij    = mu_i[j];
                const double mu_ipj   = mu_ip[j];
                const double txy_lft  = mu_ij * ((u_lt - u_lb) * inv_hy + (v_ij - v_xm) * inv_hx);
                const double txy_rgt  = mu_ipj * ((u_rt - u_rb) * inv_hy + (v_xp - v_ij) * inv_hx);
                const double tyy_cur  = (mu_ij + mu_ipj + mu_i[j + 1] + mu_ip[j + 1]) * (v_yp - v_ij);
                const double tyy_prv  = (mu_i[j - 1] + mu_ip[j - 1] + mu_ij + mu_ipj) * (v_ij - v_ym);
                const double diff_now = (txy_rgt - txy_lft) * inv_hx + (tyy_cur - tyy_prv) * half_inv_hy2;

                const double rhs = c0 * conv_now + c1 * cv1[j] + c2 * cv2[j] + d0 * diff_now + d1 * dv1[j] -
                                   (pm_i[j] - pm_i[j - 1]) * inv_hy;
                cv2[j]  = conv_now;
                dv1[j]  = diff_now;
                vt_i[j] = v_ij + dt * rhs;
            }
        }
    }
} // namespace

void ConcatNSSolver2D::init_nonnewton(Variable2D* in_mu_var,
                                      Variable2D* in_tau_xx_var,
                                      Variable2D* in_tau_yy_var,
                                      Variable2D* in_tau_xy_var,
                                      Variable2D* in_phi_var)
{
    mu_var     = in_mu_var;
    tau_xx_var = in_tau_xx_var;
    tau_yy_var = in_tau_yy_var;
    tau_xy_var = in_tau_xy_var;

    mu_field_map     = mu_var->field_map;
    tau_xx_field_map = tau_xx_var->field_map;
    tau_yy_field_map = tau_yy_var->field_map;
    tau_xy_field_map = tau_xy_var->field_map;

    tau_xx_buffer_map = tau_xx_var->buffer_map;
    tau_yy_buffer_map = tau_yy_var->buffer_map;

    PhysicsConfig& physics_cfg = PhysicsConfig::Get();
    if (physics_cfg.enable_mhd)
        init_mhd(in_phi_var);
}

void ConcatNSSolver2D::solve_nonnewton()
{
    PhysicsConfig& physics_cfg = PhysicsConfig::Get();
    if (is_sfd_enabled() && physics_cfg.model_type != 0 && physics_cfg.viscosity_relax_alpha < 1.0)
    {
        throw std::invalid_argument(
            "ConcatNSSolver2D::solve_nonnewton: SFD cannot run with viscosity_relax_alpha < 1.0 on non-Newtonian "
            "models; set viscosity_relax_alpha = 1.0.");
    }

    // 2. Calculate Viscosity (mu) based on current velocity field
    viscosity_update();

    // The corner-based viscosity field is duplicated on shared interfaces.
    // Synchronize those duplicated nodes before reconstructing the stress tensor.
    mu_shared_boundary_field_update();

    // For steady AB3(conv)+AB2(diff)+IPC with no oblique/Bz!=0 MHD, interior div(tau)
    // is reconstructed directly from u, v, mu in the predictor hot path, so only the
    // 1-2 cell boundary/seam stress strip is needed for outer boundary faces.
    bool use_inline_interior_stress = false;
    if (time_scheme == TimeScheme2D::AB3_AB2 && time_history_count >= 2 && incremental_pressure)
    {
        if (!(physics_cfg.enable_mhd && mhd_module))
        {
            use_inline_interior_stress = true;
        }
        else if (mhd_module->isBzZero())
        {
            const bool has_bx = (mhd_module->getBx() != 0.0);
            const bool has_by = (mhd_module->getBy() != 0.0);
            const bool has_ha = (mhd_module->getHa() != 0.0);
            if (!has_ha || !(has_bx && has_by))
                use_inline_interior_stress = true;
        }
    }

    // 3. Calculate Stress Tensor (tau) based on velocity and viscosity
    if (use_inline_interior_stress)
        stress_update_boundary_strip();
    else
        stress_update();

    // tau_xy is also stored as a duplicated corner field on shared interfaces.
    // Synchronize those nodes before using tau in the momentum predictor.
    tau_xy_shared_boundary_field_update();

    // 3.1 YPositivedate Stress Buffers (tau_xx, tau_yy)
    stress_buffer_update();

    if (time_scheme == TimeScheme2D::FE && !incremental_pressure)
    {
        // Default FE + non-incremental Chorin projection path (bit-for-bit preserved)
        // 4. Solve Momentum Equation (Predictor Step)
        // Replaces euler_conv_diff_inner/outer with Non-Newtonian versions
        euler_conv_diff_inner_nonnewton();
        euler_conv_diff_outer_nonnewton();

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

        // 5. YPositivedate boundary for divu (Prepare for Pressure Projection)
        phys_boundary_update();
        nondiag_shared_boundary_update();

        // 6. Pressure Correction Loop (Projection Method)
        for (int it = 0; it < corr_it; it++)
        {
            // Calculate Velocity Divergence
            velocity_div_inner();
            velocity_div_outer();

            // Solve Poisson Equation for Pressure
            normalize_pressure();
            p_solver->solve();

            // YPositivedate Pressure Boundaries
            pressure_buffer_update();

            // Correct Velocity with Pressure Gradient
            add_pressure_gradient();

            // Refresh physical and non-diagonal shared velocity buffers before the next
            // correction iteration so velocity_div_outer() reads updated velocities.
            if (it + 1 < corr_it)
            {
                phys_boundary_update();
                nondiag_shared_boundary_update();
            }
        }

        // update boundary at last to ensure other solver get xpos value at boundary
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
        euler_conv_diff_inner_nonnewton();
        euler_conv_diff_outer_nonnewton();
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

    // Evaluate MHD Lorentz acceleration at velocity time level t^n before updating u/v
    bool use_mhd_general = false;
    bool use_bz0_mhd     = false;
    if (physics_cfg.enable_mhd && mhd_module)
    {
        mhd_module->solveElectricPotential();
        if (mhd_module->isBzZero())
        {
            const bool has_bx = (mhd_module->getBx() != 0.0);
            const bool has_by = (mhd_module->getBy() != 0.0);
            const bool has_ha = (mhd_module->getHa() != 0.0);
            if (has_ha && (has_bx || has_by))
            {
                use_bz0_mhd = true;
                // Only oblique in-plane B (both Bx != 0 and By != 0) requires jz field;
                // single-axis in-plane B is evaluated algebraically inline from u or v.
                if (has_bx && has_by)
                    mhd_module->updateCurrentDensity();
            }
        }
        else
        {
            mhd_module->updateCurrentDensity();
            use_mhd_general = mhd_module->computeLorentzAcceleration(u_temp_field_map, v_temp_field_map);
        }
    }

    double c0 = 1.0, c1 = 0.0, c2 = 0.0, d0 = 1.0, d1 = 0.0;
    compute_multistep_weights(c0, c1, c2, d0, d1);
    multistep_conv_diff_nonnewton(c0, c1, c2, d0, d1, use_mhd_general, use_bz0_mhd);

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

void ConcatNSSolver2D::refresh_electric_potential_for_output()
{
    if (mhd_module && !mhd_module->isBzZero())
        mhd_module->solveElectricPotential();
}

void ConcatNSSolver2D::viscosity_update(bool apply_relaxation)
{
    PhysicsConfig& physics_cfg = PhysicsConfig::Get();

    for (auto& domain : domains)
    {
        field2& u  = *u_field_map[domain];
        field2& v  = *v_field_map[domain];
        field2& mu = *mu_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;
        if (nx < 2 || ny < 2)
            throw std::runtime_error("ConcatNSSolver2D::viscosity_update: domain grid must be at least 2x2");

        const bool   enable_spatial_smoothing = VISCOSITY_ENABLE_SPATIAL_SMOOTHING;
        const double relax_alpha              = apply_relaxation ? physics_cfg.viscosity_relax_alpha : 1.0;

        const int           mu_ny  = ny + 1;
        auto                mu_idx = [mu_ny](int i_idx, int j_idx) { return i_idx * mu_ny + j_idx; };
        std::vector<double> mu_relaxed;
        if (enable_spatial_smoothing)
            mu_relaxed.assign(static_cast<size_t>(nx + 1) * static_cast<size_t>(ny + 1), 0.0);

        double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        Domain2DUniform* xneg_adj = get_adjacent_domain(adjacency, domain, LocationType::XNegative);
        Domain2DUniform* xpos_adj = get_adjacent_domain(adjacency, domain, LocationType::XPositive);
        Domain2DUniform* yneg_adj = get_adjacent_domain(adjacency, domain, LocationType::YNegative);
        Domain2DUniform* ypos_adj = get_adjacent_domain(adjacency, domain, LocationType::YPositive);

        Domain2DUniform* xneg_yneg_adj = get_adjacent_domain(adjacency, xneg_adj, LocationType::YNegative);
        Domain2DUniform* xneg_ypos_adj = get_adjacent_domain(adjacency, xneg_adj, LocationType::YPositive);
        Domain2DUniform* xpos_yneg_adj = get_adjacent_domain(adjacency, xpos_adj, LocationType::YNegative);
        Domain2DUniform* xpos_ypos_adj = get_adjacent_domain(adjacency, xpos_adj, LocationType::YPositive);
        Domain2DUniform* yneg_xneg_adj = get_adjacent_domain(adjacency, yneg_adj, LocationType::XNegative);
        Domain2DUniform* yneg_xpos_adj = get_adjacent_domain(adjacency, yneg_adj, LocationType::XPositive);
        Domain2DUniform* ypos_xneg_adj = get_adjacent_domain(adjacency, ypos_adj, LocationType::XNegative);
        Domain2DUniform* ypos_xpos_adj = get_adjacent_domain(adjacency, ypos_adj, LocationType::XPositive);

        if ((xneg_adj != nullptr && xneg_adj->get_nx() < 2) || (xpos_adj != nullptr && xpos_adj->get_nx() < 2) ||
            (yneg_adj != nullptr && yneg_adj->get_ny() < 2) || (ypos_adj != nullptr && ypos_adj->get_ny() < 2))
        {
            throw std::runtime_error(
                "ConcatNSSolver2D::viscosity_update: adjacent domain must have at least 2 cells normal to seam");
        }

        const field2* xneg_u = (xneg_adj != nullptr) ? u_field_map.at(xneg_adj) : nullptr;
        const field2* xpos_u = (xpos_adj != nullptr) ? u_field_map.at(xpos_adj) : nullptr;
        const field2* yneg_v = (yneg_adj != nullptr) ? v_field_map.at(yneg_adj) : nullptr;
        const field2* ypos_v = (ypos_adj != nullptr) ? v_field_map.at(ypos_adj) : nullptr;

        const double* xneg_u_yneg_buf = (xneg_adj != nullptr) ? u_buffer_map.at(xneg_adj).at(LocationType::YNegative) : nullptr;
        const double* xneg_u_ypos_buf = (xneg_adj != nullptr) ? u_buffer_map.at(xneg_adj).at(LocationType::YPositive) : nullptr;
        const double* xpos_u_yneg_buf = (xpos_adj != nullptr) ? u_buffer_map.at(xpos_adj).at(LocationType::YNegative) : nullptr;
        const double* xpos_u_ypos_buf = (xpos_adj != nullptr) ? u_buffer_map.at(xpos_adj).at(LocationType::YPositive) : nullptr;

        const double* yneg_v_xneg_buf = (yneg_adj != nullptr) ? v_buffer_map.at(yneg_adj).at(LocationType::XNegative) : nullptr;
        const double* yneg_v_xpos_buf = (yneg_adj != nullptr) ? v_buffer_map.at(yneg_adj).at(LocationType::XPositive) : nullptr;
        const double* ypos_v_xneg_buf = (ypos_adj != nullptr) ? v_buffer_map.at(ypos_adj).at(LocationType::XNegative) : nullptr;
        const double* ypos_v_xpos_buf = (ypos_adj != nullptr) ? v_buffer_map.at(ypos_adj).at(LocationType::XPositive) : nullptr;

        const field2* xneg_yneg_u = (xneg_yneg_adj != nullptr) ? u_field_map.at(xneg_yneg_adj) : nullptr;
        const field2* xneg_ypos_u = (xneg_ypos_adj != nullptr) ? u_field_map.at(xneg_ypos_adj) : nullptr;
        const field2* xpos_yneg_u = (xpos_yneg_adj != nullptr) ? u_field_map.at(xpos_yneg_adj) : nullptr;
        const field2* xpos_ypos_u = (xpos_ypos_adj != nullptr) ? u_field_map.at(xpos_ypos_adj) : nullptr;
        const field2* yneg_xneg_v = (yneg_xneg_adj != nullptr) ? v_field_map.at(yneg_xneg_adj) : nullptr;
        const field2* yneg_xpos_v = (yneg_xpos_adj != nullptr) ? v_field_map.at(yneg_xpos_adj) : nullptr;
        const field2* ypos_xneg_v = (ypos_xneg_adj != nullptr) ? v_field_map.at(ypos_xneg_adj) : nullptr;
        const field2* ypos_xpos_v = (ypos_xpos_adj != nullptr) ? v_field_map.at(ypos_xpos_adj) : nullptr;

        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, u_var, adjacency, u_field_map, u_buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, v_var, adjacency, v_field_map, v_buffer_map);
        const bool compute_top_right_corner = ((xpos_adj != nullptr) == (ypos_adj != nullptr));

        auto has_zero_boundary_value =
            [](Variable2D* variable, Domain2DUniform* current_domain, LocationType location, int count) {
                const auto has_domain_it = variable->has_boundary_value_map.find(current_domain);
                if (has_domain_it == variable->has_boundary_value_map.end())
                    return true;
                const auto has_location_it = has_domain_it->second.find(location);
                if (has_location_it == has_domain_it->second.end() || !has_location_it->second)
                    return true;

                const double* values = variable->boundary_value_map.at(current_domain).at(location);
                for (int index = 0; index < count; ++index)
                    if (values[index] != 0.0)
                        return false;
                return true;
            };

        const bool x_symmetry =
            get_boundary_type_or_null(u_var, domain, LocationType::XNegative) == PDEBoundaryType::Dirichlet &&
            get_boundary_type_or_null(v_var, domain, LocationType::XNegative) == PDEBoundaryType::Neumann &&
            has_zero_boundary_value(u_var, domain, LocationType::XNegative, ny) &&
            has_zero_boundary_value(v_var, domain, LocationType::XNegative, ny);
        const bool y_symmetry =
            get_boundary_type_or_null(u_var, domain, LocationType::YNegative) == PDEBoundaryType::Neumann &&
            get_boundary_type_or_null(v_var, domain, LocationType::YNegative) == PDEBoundaryType::Dirichlet &&
            has_zero_boundary_value(u_var, domain, LocationType::YNegative, nx) &&
            has_zero_boundary_value(v_var, domain, LocationType::YNegative, nx);

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;

        // Helper to get u at (i, j) handling boundaries safely (including (nx, ny))
        // u is defined at (i, j+0.5) for i in [0, nx], j in [-1, ny]
        auto get_u = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(i,
                                       j,
                                       nx,
                                       ny,
                                       u,
                                       u_xneg_buffer,
                                       u_xpos_buffer,
                                       u_yneg_buffer,
                                       u_ypos_buffer,
                                       u_xpos_yneg_corner);
        };

        // Helper to get v at (i, j) handling boundaries safely (including (nx, ny))
        // v is defined at (i+0.5, j) for i in [-1, nx], j in [0, ny]
        auto get_v = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(i,
                                       j,
                                       nx,
                                       ny,
                                       v,
                                       v_xneg_buffer,
                                       v_xpos_buffer,
                                       v_yneg_buffer,
                                       v_ypos_buffer,
                                       v_xneg_ypos_corner);
        };

        // Helper lambda for du/dx at (i_idx, j_idx) where u is defined.
        // Uses true 2nd-order cross-seam centered differences across Adjacented seams
        // when both sides of the row are fluid/compatible flat boundaries, and stays
        // one-sided on wall-bounded rows at re-entrant corners.
        auto calc_du_dx_row = [&](int i_idx, int j_idx) -> double {
            if (i_idx > 0 && i_idx < nx)
                return (get_u(i_idx + 1, j_idx) - get_u(i_idx - 1, j_idx)) / (2.0 * hx);
            else if (i_idx == 0)
            {
                if (x_symmetry)
                    return get_u(1, j_idx) / hx;
                if (xneg_adj != nullptr)
                {
                    const int    adj_nx = xneg_adj->get_nx();
                    const double adj_hx = xneg_adj->hx;
                    if (j_idx >= 0 && j_idx < ny)
                    {
                        return centered_derivative_3pt((*xneg_u)(adj_nx - 1, j_idx), u(0, j_idx), u(1, j_idx), adj_hx, hx);
                    }
                    if (j_idx == -1)
                    {
                        if (yneg_adj == nullptr && xneg_yneg_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                xneg_u_yneg_buf[adj_nx - 1], u_yneg_buffer[0], u_yneg_buffer[1], adj_hx, hx);
                        }
                        if (yneg_adj != nullptr && xneg_yneg_adj != nullptr)
                        {
                            return centered_derivative_3pt((*xneg_yneg_u)(xneg_yneg_adj->get_nx() - 1,
                                                                          xneg_yneg_adj->get_ny() - 1),
                                                           u_yneg_buffer[0],
                                                           u_yneg_buffer[1],
                                                           adj_hx,
                                                           hx);
                        }
                    }
                    else if (j_idx == ny)
                    {
                        if (ypos_adj == nullptr && xneg_ypos_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                xneg_u_ypos_buf[adj_nx - 1], u_ypos_buffer[0], u_ypos_buffer[1], adj_hx, hx);
                        }
                        if (ypos_adj != nullptr && xneg_ypos_adj != nullptr)
                        {
                            return centered_derivative_3pt(
                                (*xneg_ypos_u)(xneg_ypos_adj->get_nx() - 1, 0), u_ypos_buffer[0], u_ypos_buffer[1], adj_hx, hx);
                        }
                    }
                }
                return (-3.0 * get_u(0, j_idx) + 4.0 * get_u(1, j_idx) - get_u(2, j_idx)) /
                       (2.0 * hx); // Forward difference at 2nd-order accuracy
            }
            else // i_idx == nx
            {
                if (xpos_adj != nullptr)
                {
                    const double adj_hx = xpos_adj->hx;
                    if (j_idx >= 0 && j_idx < ny)
                    {
                        return centered_derivative_3pt(
                            u(nx - 1, j_idx), u_xpos_buffer[j_idx], (*xpos_u)(1, j_idx), hx, adj_hx);
                    }
                    if (j_idx == -1)
                    {
                        if (yneg_adj == nullptr && xpos_yneg_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                u_yneg_buffer[nx - 1], u_xpos_yneg_corner, xpos_u_yneg_buf[1], hx, adj_hx);
                        }
                        if (yneg_adj != nullptr && xpos_yneg_adj != nullptr)
                        {
                            return centered_derivative_3pt(u_yneg_buffer[nx - 1],
                                                           u_xpos_yneg_corner,
                                                           (*xpos_yneg_u)(1, xpos_yneg_adj->get_ny() - 1),
                                                           hx,
                                                           adj_hx);
                        }
                    }
                    else if (j_idx == ny)
                    {
                        if (ypos_adj == nullptr && xpos_ypos_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                u_ypos_buffer[nx - 1], u_xpos_ypos_corner, xpos_u_ypos_buf[1], hx, adj_hx);
                        }
                        if (ypos_adj != nullptr && xpos_ypos_adj != nullptr)
                        {
                            return centered_derivative_3pt(
                                u_ypos_buffer[nx - 1], u_xpos_ypos_corner, (*xpos_ypos_u)(1, 0), hx, adj_hx);
                        }
                    }
                }
                return (3.0 * get_u(nx, j_idx) - 4.0 * get_u(nx - 1, j_idx) + get_u(nx - 2, j_idx)) /
                       (2.0 * hx); // Backward difference at 2nd-order accuracy
            }
        };

        // Helper lambda for dv/dy at (i_idx, j_idx) where v is defined.
        auto calc_dv_dy_col = [&](int i_idx, int j_idx) -> double {
            if (j_idx > 0 && j_idx < ny)
                return (get_v(i_idx, j_idx + 1) - get_v(i_idx, j_idx - 1)) / (2.0 * hy);
            else if (j_idx == 0)
            {
                if (y_symmetry)
                    return get_v(i_idx, 1) / hy;
                if (yneg_adj != nullptr)
                {
                    const int    adj_ny = yneg_adj->get_ny();
                    const double adj_hy = yneg_adj->hy;
                    if (i_idx >= 0 && i_idx < nx)
                    {
                        return centered_derivative_3pt((*yneg_v)(i_idx, adj_ny - 1), v(i_idx, 0), v(i_idx, 1), adj_hy, hy);
                    }
                    if (i_idx == -1)
                    {
                        if (xneg_adj == nullptr && yneg_xneg_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                yneg_v_xneg_buf[adj_ny - 1], v_xneg_buffer[0], v_xneg_buffer[1], adj_hy, hy);
                        }
                        if (xneg_adj != nullptr && yneg_xneg_adj != nullptr)
                        {
                            return centered_derivative_3pt((*yneg_xneg_v)(yneg_xneg_adj->get_nx() - 1,
                                                                          yneg_xneg_adj->get_ny() - 1),
                                                           v_xneg_buffer[0],
                                                           v_xneg_buffer[1],
                                                           adj_hy,
                                                           hy);
                        }
                    }
                    else if (i_idx == nx)
                    {
                        if (xpos_adj == nullptr && yneg_xpos_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                yneg_v_xpos_buf[adj_ny - 1], v_xpos_buffer[0], v_xpos_buffer[1], adj_hy, hy);
                        }
                        if (xpos_adj != nullptr && yneg_xpos_adj != nullptr)
                        {
                            return centered_derivative_3pt(
                                (*yneg_xpos_v)(0, yneg_xpos_adj->get_ny() - 1), v_xpos_buffer[0], v_xpos_buffer[1], adj_hy, hy);
                        }
                    }
                }
                return (-3.0 * get_v(i_idx, 0) + 4.0 * get_v(i_idx, 1) - get_v(i_idx, 2)) /
                       (2.0 * hy); // Forward difference at 2nd-order accuracy
            }
            else // j_idx == ny
            {
                if (ypos_adj != nullptr)
                {
                    const double adj_hy = ypos_adj->hy;
                    if (i_idx >= 0 && i_idx < nx)
                    {
                        return centered_derivative_3pt(
                            v(i_idx, ny - 1), v_ypos_buffer[i_idx], (*ypos_v)(i_idx, 1), hy, adj_hy);
                    }
                    if (i_idx == -1)
                    {
                        if (xneg_adj == nullptr && ypos_xneg_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                v_xneg_buffer[ny - 1], v_xneg_ypos_corner, ypos_v_xneg_buf[1], hy, adj_hy);
                        }
                        if (xneg_adj != nullptr && ypos_xneg_adj != nullptr)
                        {
                            return centered_derivative_3pt(v_xneg_buffer[ny - 1],
                                                           v_xneg_ypos_corner,
                                                           (*ypos_xneg_v)(ypos_xneg_adj->get_nx() - 1, 1),
                                                           hy,
                                                           adj_hy);
                        }
                    }
                    else if (i_idx == nx)
                    {
                        if (xpos_adj == nullptr && ypos_xpos_adj == nullptr)
                        {
                            return centered_derivative_3pt(
                                v_xpos_buffer[ny - 1], v_xpos_ypos_corner, ypos_v_xpos_buf[1], hy, adj_hy);
                        }
                        if (xpos_adj != nullptr && ypos_xpos_adj != nullptr)
                        {
                            return centered_derivative_3pt(
                                v_xpos_buffer[ny - 1], v_xpos_ypos_corner, (*ypos_xpos_v)(0, 1), hy, adj_hy);
                        }
                    }
                }
                return (3.0 * get_v(i_idx, ny) - 4.0 * get_v(i_idx, ny - 1) + get_v(i_idx, ny - 2)) /
                       (2.0 * hy); // Backward difference at 2nd-order accuracy
            }
        };

        // First pass: calculate viscosity at Nodes (nx+1, ny+1).
        // Include (nx, ny) when both XPositive and YPositive are Adjacented (junction corner).
        // Interior nodes [1..nx-2] x [1..ny-2] use branch-free direct array reads;
        // boundary/seam/corner nodes use the exact boundary/seam helpers above.
        const double inv_hx  = 1.0 / hx;
        const double inv_hy  = 1.0 / hy;
        const double inv_2hx = 1.0 / (2.0 * hx);
        const double inv_2hy = 1.0 / (2.0 * hy);

        const double hx_xneg_adj      = (xneg_adj != nullptr) ? xneg_adj->hx : hx;
        const double hx_xpos_adj      = (xpos_adj != nullptr) ? xpos_adj->hx : hx;
        const double hy_yneg_adj      = (yneg_adj != nullptr) ? yneg_adj->hy : hy;
        const double hy_ypos_adj      = (ypos_adj != nullptr) ? ypos_adj->hy : hy;
        const double inv_hx_xneg_seam = (hx_xneg_adj == hx) ? inv_hx : (1.0 / (0.5 * (hx + hx_xneg_adj)));
        const double inv_hx_xpos_seam = (hx_xpos_adj == hx) ? inv_hx : (1.0 / (0.5 * (hx + hx_xpos_adj)));
        const double inv_hy_yneg_seam = (hy_yneg_adj == hy) ? inv_hy : (1.0 / (0.5 * (hy + hy_yneg_adj)));
        const double inv_hy_ypos_seam = (hy_ypos_adj == hy) ? inv_hy : (1.0 / (0.5 * (hy + hy_ypos_adj)));

        auto write_node_mu = [&](int i_idx, int j_idx, double gamma_dot) {
            const double mu_new = calc_viscosity_by_model(gamma_dot, physics_cfg);
            const double mu_old = mu(i_idx, j_idx);
            const double mu_val = (mu_old <= 0.0 || relax_alpha >= 1.0) ?
                                      mu_new :
                                      (relax_alpha * mu_new + (1.0 - relax_alpha) * mu_old);
            if (enable_spatial_smoothing)
                mu_relaxed[mu_idx(i_idx, j_idx)] = mu_val;
            else
                mu(i_idx, j_idx) = mu_val;
        };

        auto eval_boundary_node = [&](int i_idx, int j_idx) {
            const double val_u_j   = get_u(i_idx, j_idx);
            const double val_u_jm1 = get_u(i_idx, j_idx - 1);
            const double inv_hy_du =
                (j_idx == 0) ? inv_hy_yneg_seam : ((j_idx == ny) ? inv_hy_ypos_seam : inv_hy);
            const double du_dy = (val_u_j - val_u_jm1) * inv_hy_du;

            const double val_v_i   = get_v(i_idx, j_idx);
            const double val_v_im1 = get_v(i_idx - 1, j_idx);
            const double inv_hx_dv =
                (i_idx == 0) ? inv_hx_xneg_seam : ((i_idx == nx) ? inv_hx_xpos_seam : inv_hx);
            const double dv_dx = (val_v_i - val_v_im1) * inv_hx_dv;

            const double du_dx_hi = calc_du_dx_row(i_idx, j_idx);
            const double du_dx_lo = calc_du_dx_row(i_idx, j_idx - 1);
            double       du_dx;
            if (j_idx == 0 && hy_yneg_adj != hy)
                du_dx = (hy_yneg_adj * du_dx_hi + hy * du_dx_lo) / (hy + hy_yneg_adj);
            else if (j_idx == ny && hy_ypos_adj != hy)
                du_dx = (hy * du_dx_hi + hy_ypos_adj * du_dx_lo) / (hy + hy_ypos_adj);
            else
                du_dx = 0.5 * (du_dx_hi + du_dx_lo);

            const double dv_dy_hi = calc_dv_dy_col(i_idx, j_idx);
            const double dv_dy_lo = calc_dv_dy_col(i_idx - 1, j_idx);
            double       dv_dy;
            if (i_idx == 0 && hx_xneg_adj != hx)
                dv_dy = (hx_xneg_adj * dv_dy_hi + hx * dv_dy_lo) / (hx + hx_xneg_adj);
            else if (i_idx == nx && hx_xpos_adj != hx)
                dv_dy = (hx * dv_dy_hi + hx_xpos_adj * dv_dy_lo) / (hx + hx_xpos_adj);
            else
                dv_dy = 0.5 * (dv_dy_hi + dv_dy_lo);

            const double gamma_dot = std::sqrt(2.0 * (du_dx * du_dx + dv_dy * dv_dy) + (du_dy + dv_dx) * (du_dy + dv_dx));
            write_node_mu(i_idx, j_idx, gamma_dot);
        };

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i <= nx; i++)
        {
            const int j_end = (i == nx && !compute_top_right_corner) ? ny : ny + 1;
            if (i >= 1 && i <= nx - 2 && ny >= 3)
            {
                eval_boundary_node(i, 0);
                for (int j = 1; j <= ny - 2; j++)
                {
                    const double du_dy = (u(i, j) - u(i, j - 1)) * inv_hy;
                    const double dv_dx = (v(i, j) - v(i - 1, j)) * inv_hx;
                    const double du_dx = 0.5 * ((u(i + 1, j) - u(i - 1, j)) * inv_2hx +
                                                (u(i + 1, j - 1) - u(i - 1, j - 1)) * inv_2hx);
                    const double dv_dy = 0.5 * ((v(i, j + 1) - v(i, j - 1)) * inv_2hy +
                                                (v(i - 1, j + 1) - v(i - 1, j - 1)) * inv_2hy);
                    const double gamma_dot =
                        std::sqrt(2.0 * (du_dx * du_dx + dv_dy * dv_dy) + (du_dy + dv_dx) * (du_dy + dv_dx));
                    write_node_mu(i, j, gamma_dot);
                }
                eval_boundary_node(i, ny - 1);
                eval_boundary_node(i, ny);
            }
            else
            {
                for (int j = 0; j < j_end; j++)
                    eval_boundary_node(i, j);
            }
        }

        // Second pass: spatial smoothing (only executed when enabled)
        if (enable_spatial_smoothing)
        {
            OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
            for (int i = 0; i <= nx; i++)
            {
                int j_end = (i == nx && !compute_top_right_corner) ? ny : ny + 1;
                for (int j = 0; j < j_end; j++)
                {
                    int    center_idx = mu_idx(i, j);
                    double mu_center  = mu_relaxed[center_idx];

                    if (i == 0 || i == nx || j == 0 || j == ny)
                    {
                        mu(i, j) = mu_center;
                        continue;
                    }

                    const double mu_left  = mu_relaxed[mu_idx(i - 1, j)];
                    const double mu_right = mu_relaxed[mu_idx(i + 1, j)];
                    const double mu_down  = mu_relaxed[mu_idx(i, j - 1)];
                    const double mu_up    = mu_relaxed[mu_idx(i, j + 1)];

                    mu(i, j) = VISCOSITY_SMOOTH_CENTER_WEIGHT * mu_center +
                               VISCOSITY_SMOOTH_NEIGHBOR_WEIGHT * (mu_left + mu_right + mu_down + mu_up);
                }
            }
        }
    }
}

void ConcatNSSolver2D::mu_shared_boundary_field_update()
{
    if (mu_var == nullptr)
        throw std::runtime_error("ConcatNSSolver2D::mu_shared_boundary_field_update: mu_var is null");
    if (mu_var->position_type != VariablePositionType::Corner)
        throw std::runtime_error("ConcatNSSolver2D::mu_shared_boundary_field_update: mu must be a corner field");

    // mu is stored redundantly on corner nodes along shared interfaces. Collapse
    // those duplicates before stress reconstruction so every physical node has one value.
    shared_corner_field_average_update(domains, mu_field_map, u_var->boundary_type_map);
}

void ConcatNSSolver2D::tau_xy_shared_boundary_field_update()
{
    if (tau_xy_var == nullptr)
        throw std::runtime_error("ConcatNSSolver2D::tau_xy_shared_boundary_field_update: tau_xy_var is null");
    if (tau_xy_var->position_type != VariablePositionType::Corner)
        throw std::runtime_error(
            "ConcatNSSolver2D::tau_xy_shared_boundary_field_update: tau_xy must be a corner field");

    // tau_xy uses the same corner-node layout as mu, so shared-interface nodes
    // must also be averaged before they enter the predictor div(tau) stencil.
    shared_corner_field_average_update(domains, tau_xy_field_map, u_var->boundary_type_map);
}

void ConcatNSSolver2D::stress_buffer_update()
{
    PhysicsConfig& physics_cfg = PhysicsConfig::Get();

    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;

        double* tau_xx_xneg_buffer = tau_xx_buffer_map[domain][LocationType::XNegative];
        double* tau_yy_yneg_buffer = tau_yy_buffer_map[domain][LocationType::YNegative];

        // Helper to get u at (i, j) handling boundaries
        auto get_u = [&](int i_idx, int j_idx) {
            return get_u_with_boundary(i_idx,
                                       j_idx,
                                       nx,
                                       ny,
                                       u,
                                       u_xneg_buffer,
                                       u_xpos_buffer,
                                       u_yneg_buffer,
                                       u_ypos_buffer,
                                       u_xpos_yneg_corner);
        };

        // Helper to get v at (i, j) handling boundaries
        auto get_v = [&](int i_idx, int j_idx) {
            return get_v_with_boundary(i_idx,
                                       j_idx,
                                       nx,
                                       ny,
                                       v,
                                       v_xneg_buffer,
                                       v_xpos_buffer,
                                       v_yneg_buffer,
                                       v_ypos_buffer,
                                       v_xneg_ypos_corner);
        };

        // Fill the ghost-cell normal stresses used by the outer momentum stencil.
        // Shared interfaces reuse the neighboring domain's center stress directly;
        // physical boundaries still reconstruct ghost stress from the local field.

        // 1. Update tau_xx xneg buffer (at ghost cell -1, j)
        if (u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented)
        {
            Domain2DUniform* adj_domain = adjacency[domain][LocationType::XNegative];
            field2&          adj_tau_xx = *tau_xx_field_map[adj_domain];
            int              adj_nx     = adj_domain->get_nx();

            copy_x_to_buffer(tau_xx_xneg_buffer, adj_tau_xx, adj_nx - 1);
        }
        else
        {
            for (int j = 0; j < ny; j++)
            {
                // Calculate tau_xx at ghost cell (-1, j)
                // 1. du/dx at (-0.5, j+0.5)
                // u(0, j) is at x=0, u_xneg_buffer[j] is at x=-1
                double du_dx_ghost = (u(0, j) - u_xneg_buffer[j]) / hx;

                // 2. dv/dy at (-0.5, j+0.5)
                // v_xneg_buffer is at x=-0.5. Need dy.
                // v_xneg_buffer[j] is at y=j, v_xneg_buffer[j+1] is at y=j+1
                // Use get_v to handle corner cases safely
                double v_xneg_j    = get_v(-1, j);
                double v_xneg_jp1  = get_v(-1, j + 1);
                double dv_dy_ghost = (v_xneg_jp1 - v_xneg_j) / hy;

                // 3. du/dy at (-0.5, j+0.5)
                // Average of du/dy at x=-1 (u_xneg_buffer) and x=0 (u(0, j))
                auto get_du_dy_col = [&](int col_idx) {
                    if (j == 0)
                    {
                        if (ny >= 3)
                            return (-3.0 * get_u(col_idx, 0) + 4.0 * get_u(col_idx, 1) - get_u(col_idx, 2)) /
                                   (2.0 * hy);
                        else
                            return (get_u(col_idx, 1) - get_u(col_idx, 0)) / hy;
                    }
                    else if (j == ny - 1)
                    {
                        if (ny >= 3)
                            return (3.0 * get_u(col_idx, ny - 1) - 4.0 * get_u(col_idx, ny - 2) +
                                    get_u(col_idx, ny - 3)) /
                                   (2.0 * hy);
                        else
                            return (get_u(col_idx, ny - 1) - get_u(col_idx, ny - 2)) / hy;
                    }
                    else
                    {
                        return (get_u(col_idx, j + 1) - get_u(col_idx, j - 1)) / (2.0 * hy);
                    }
                };

                double du_dy_xneg  = get_du_dy_col(-1);
                double du_dy_0     = get_du_dy_col(0);
                double du_dy_ghost = 0.5 * (du_dy_xneg + du_dy_0);

                // 4. dv/dx at (-0.5, j+0.5)
                // Need dv/dx at x=-0.5.
                // Points: x=-0.5 (v_xneg), x=0.5 (v0), x=1.5 (v1)
                auto get_dv_dx_node = [&](int k) {
                    double v_l = get_v(-1, k);
                    double v_0 = get_v(0, k);
                    if (nx >= 2)
                    {
                        double v_1 = get_v(1, k);
                        return (-3.0 * v_l + 4.0 * v_0 - v_1) / (2.0 * hx);
                    }
                    else
                    {
                        return (v_0 - v_l) / hx;
                    }
                };
                double dv_dx_ghost = 0.5 * (get_dv_dx_node(j) + get_dv_dx_node(j + 1));

                // 5. Gamma Dot
                double gamma_dot = std::sqrt(2.0 * (du_dx_ghost * du_dx_ghost + dv_dy_ghost * dv_dy_ghost) +
                                             (du_dy_ghost + dv_dx_ghost) * (du_dy_ghost + dv_dx_ghost));

                // 6. Viscosity
                double mu_val = calc_viscosity_by_model(gamma_dot, physics_cfg);

                tau_xx_xneg_buffer[j] = 2.0 * mu_val * du_dx_ghost;
            }
        }

        // 2. Update tau_yy yneg buffer (at ghost cell i, -1)
        if (u_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented)
        {
            Domain2DUniform* adj_domain = adjacency[domain][LocationType::YNegative];
            field2&          adj_tau_yy = *tau_yy_field_map[adj_domain];
            int              adj_ny     = adj_domain->get_ny();

            copy_y_to_buffer(tau_yy_yneg_buffer, adj_tau_yy, adj_ny - 1);
        }
        else
        {
            for (int i = 0; i < nx; i++)
            {
                // Calculate tau_yy at ghost cell (i, -1)
                // 1. dv/dy at (i+0.5, -0.5)
                // v(i, 0) is at y=0, v_yneg_buffer[i] is at y=-1
                double dv_dy_ghost = (v(i, 0) - v_yneg_buffer[i]) / hy;

                // 2. du/dx at (i+0.5, -0.5)
                // u_yneg_buffer is at y=-0.5. Need dx.
                // u_yneg_buffer[i] is at x=i, u_yneg_buffer[i+1] is at x=i+1
                // Use get_u to handle corner cases safely
                double u_yneg_i    = get_u(i, -1);
                double u_yneg_ip1  = get_u(i + 1, -1);
                double du_dx_ghost = (u_yneg_ip1 - u_yneg_i) / hx;

                // 3. dv/dx at (i+0.5, -0.5)
                // Average of dv/dx at y=-1 (v_yneg_buffer) and y=0 (v(i, 0))
                auto get_dv_dx_row = [&](int row_idx) {
                    if (i == 0)
                    {
                        if (nx >= 3)
                            return (-3.0 * get_v(0, row_idx) + 4.0 * get_v(1, row_idx) - get_v(2, row_idx)) /
                                   (2.0 * hx);
                        else
                            return (get_v(1, row_idx) - get_v(0, row_idx)) / hx;
                    }
                    else if (i == nx - 1)
                    {
                        if (nx >= 3)
                            return (3.0 * get_v(nx - 1, row_idx) - 4.0 * get_v(nx - 2, row_idx) +
                                    get_v(nx - 3, row_idx)) /
                                   (2.0 * hx);
                        else
                            return (get_v(nx - 1, row_idx) - get_v(nx - 2, row_idx)) / hx;
                    }
                    else
                    {
                        return (get_v(i + 1, row_idx) - get_v(i - 1, row_idx)) / (2.0 * hx);
                    }
                };

                double dv_dx_yneg  = get_dv_dx_row(-1);
                double dv_dx_0     = get_dv_dx_row(0);
                double dv_dx_ghost = 0.5 * (dv_dx_yneg + dv_dx_0);

                // 4. du/dy at (i+0.5, -0.5)
                // Need du/dy at y=-0.5.
                // Points: y=-0.5 (u_yneg), y=0.5 (u0), y=1.5 (u1)
                auto get_du_dy_node = [&](int k) {
                    double u_d = get_u(k, -1);
                    double u_0 = get_u(k, 0);
                    if (ny >= 2)
                    {
                        double u_1 = get_u(k, 1);
                        return (-3.0 * u_d + 4.0 * u_0 - u_1) / (2.0 * hy);
                    }
                    else
                    {
                        return (u_0 - u_d) / hy;
                    }
                };
                double du_dy_ghost = 0.5 * (get_du_dy_node(i) + get_du_dy_node(i + 1));

                // 5. Gamma Dot
                double gamma_dot = std::sqrt(2.0 * (du_dx_ghost * du_dx_ghost + dv_dy_ghost * dv_dy_ghost) +
                                             (du_dy_ghost + dv_dx_ghost) * (du_dy_ghost + dv_dx_ghost));

                // 6. Viscosity
                double mu_val = calc_viscosity_by_model(gamma_dot, physics_cfg);

                tau_yy_yneg_buffer[i] = 2.0 * mu_val * dv_dy_ghost;
            }
        }
    }
}

void ConcatNSSolver2D::stress_update()
{
    for (auto& domain : domains)
    {
        field2& u      = *u_field_map[domain];
        field2& v      = *v_field_map[domain];
        field2& mu     = *mu_field_map[domain];
        field2& tau_xx = *tau_xx_field_map[domain];
        field2& tau_yy = *tau_yy_field_map[domain];
        field2& tau_xy = *tau_xy_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, u_var, adjacency, u_field_map, u_buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, v_var, adjacency, v_field_map, v_buffer_map);

        const bool has_xpos_adj             = get_adjacent_domain(adjacency, domain, LocationType::XPositive) != nullptr;
        const bool has_ypos_adj             = get_adjacent_domain(adjacency, domain, LocationType::YPositive) != nullptr;
        const bool compute_top_right_corner = (has_xpos_adj == has_ypos_adj);

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;

        // Helper to get u at (i, j) handling boundaries safely for tau_xy calculation
        auto get_u = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(i,
                                       j,
                                       nx,
                                       ny,
                                       u,
                                       u_xneg_buffer,
                                       u_xpos_buffer,
                                       u_yneg_buffer,
                                       u_ypos_buffer,
                                       u_xpos_yneg_corner);
        };

        // Helper to get v at (i, j) handling boundaries safely for tau_xy calculation
        auto get_v = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(i,
                                       j,
                                       nx,
                                       ny,
                                       v,
                                       v_xneg_buffer,
                                       v_xpos_buffer,
                                       v_yneg_buffer,
                                       v_ypos_buffer,
                                       v_xneg_ypos_corner);
        };

        // 1. Calculate Normal Stresses (tau_xx, tau_yy) at Centers
        // Loop over cells (i, j)
        const double inv_hx = 1.0 / hx;
        const double inv_hy = 1.0 / hy;

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx; i++)
        {
            if (i < nx - 1)
            {
                for (int j = 0; j < ny - 1; j++)
                {
                    const double mu_cen = 0.25 * (mu(i, j) + mu(i + 1, j) + mu(i, j + 1) + mu(i + 1, j + 1));
                    const double du_dx  = (u(i + 1, j) - u(i, j)) * inv_hx;
                    const double dv_dy  = (v(i, j + 1) - v(i, j)) * inv_hy;
                    tau_xx(i, j)        = 2.0 * mu_cen * du_dx;
                    tau_yy(i, j)        = 2.0 * mu_cen * dv_dy;
                }
                const int    j      = ny - 1;
                const double mu_cen = 0.25 * (mu(i, j) + mu(i + 1, j) + mu(i, j + 1) + mu(i + 1, j + 1));
                const double du_dx  = (u(i + 1, j) - u(i, j)) * inv_hx;
                const double dv_dy  = (v_ypos_buffer[i] - v(i, j)) * inv_hy;
                tau_xx(i, j)        = 2.0 * mu_cen * du_dx;
                tau_yy(i, j)        = 2.0 * mu_cen * dv_dy;
            }
            else
            {
                for (int j = 0; j < ny; j++)
                {
                    const double mu_cen = 0.25 * (mu(i, j) + mu(i + 1, j) + mu(i, j + 1) + mu(i + 1, j + 1));
                    const double du_dx  = (u_xpos_buffer[j] - u(i, j)) * inv_hx;
                    const double dv_dy  = ((j < ny - 1 ? v(i, j + 1) : v_ypos_buffer[i]) - v(i, j)) * inv_hy;
                    tau_xx(i, j)        = 2.0 * mu_cen * du_dx;
                    tau_yy(i, j)        = 2.0 * mu_cen * dv_dy;
                }
            }
        }

        // 2. Calculate Shear Stress (tau_xy) at Nodes
        // Loop over nodes (i, j) from 0 to nx, 0 to ny
        // Include (nx, ny) when both XPositive and YPositive are Adjacented (junction corner).
        Domain2DUniform* xneg_adj = get_adjacent_domain(adjacency, domain, LocationType::XNegative);
        Domain2DUniform* xpos_adj = get_adjacent_domain(adjacency, domain, LocationType::XPositive);
        Domain2DUniform* yneg_adj = get_adjacent_domain(adjacency, domain, LocationType::YNegative);
        Domain2DUniform* ypos_adj = get_adjacent_domain(adjacency, domain, LocationType::YPositive);
        const double inv_hx_xneg_seam =
            (xneg_adj != nullptr && xneg_adj->hx != hx) ? (1.0 / (0.5 * (hx + xneg_adj->hx))) : inv_hx;
        const double inv_hx_xpos_seam =
            (xpos_adj != nullptr && xpos_adj->hx != hx) ? (1.0 / (0.5 * (hx + xpos_adj->hx))) : inv_hx;
        const double inv_hy_yneg_seam =
            (yneg_adj != nullptr && yneg_adj->hy != hy) ? (1.0 / (0.5 * (hy + yneg_adj->hy))) : inv_hy;
        const double inv_hy_ypos_seam =
            (ypos_adj != nullptr && ypos_adj->hy != hy) ? (1.0 / (0.5 * (hy + ypos_adj->hy))) : inv_hy;

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i <= nx; i++)
        {
            const int j_end = (i == nx && !compute_top_right_corner) ? ny : ny + 1;
            if (i >= 1 && i <= nx - 1 && ny >= 2)
            {
                {
                    const double du_dy = (u(i, 0) - u_yneg_buffer[i]) * inv_hy_yneg_seam;
                    const double dv_dx = (v(i, 0) - v(i - 1, 0)) * inv_hx;
                    tau_xy(i, 0)       = mu(i, 0) * (du_dy + dv_dx);
                }
                for (int j = 1; j <= ny - 1; j++)
                {
                    const double du_dy = (u(i, j) - u(i, j - 1)) * inv_hy;
                    const double dv_dx = (v(i, j) - v(i - 1, j)) * inv_hx;
                    tau_xy(i, j)       = mu(i, j) * (du_dy + dv_dx);
                }
                {
                    const double du_dy = (u_ypos_buffer[i] - u(i, ny - 1)) * inv_hy_ypos_seam;
                    const double dv_dx = (v_ypos_buffer[i] - v_ypos_buffer[i - 1]) * inv_hx;
                    tau_xy(i, ny)      = mu(i, ny) * (du_dy + dv_dx);
                }
            }
            else
            {
                const double inv_hx_dv =
                    (i == 0) ? inv_hx_xneg_seam : ((i == nx) ? inv_hx_xpos_seam : inv_hx);
                for (int j = 0; j < j_end; j++)
                {
                    const double inv_hy_du =
                        (j == 0) ? inv_hy_yneg_seam : ((j == ny) ? inv_hy_ypos_seam : inv_hy);
                    const double du_dy = (get_u(i, j) - get_u(i, j - 1)) * inv_hy_du;
                    const double dv_dx = (get_v(i, j) - get_v(i - 1, j)) * inv_hx_dv;
                    tau_xy(i, j)       = mu(i, j) * (du_dy + dv_dx);
                }
            }
        }
    }
}

void ConcatNSSolver2D::stress_update_boundary_strip()
{
    for (auto& domain : domains)
    {
        field2& u      = *u_field_map[domain];
        field2& v      = *v_field_map[domain];
        field2& mu     = *mu_field_map[domain];
        field2& tau_xx = *tau_xx_field_map[domain];
        field2& tau_yy = *tau_yy_field_map[domain];
        field2& tau_xy = *tau_xy_field_map[domain];

        const int    nx     = u.get_nx();
        const int    ny     = u.get_ny();
        const double hx     = domain->hx;
        const double hy     = domain->hy;
        const double inv_hx = 1.0 / hx;
        const double inv_hy = 1.0 / hy;

        double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, u_var, adjacency, u_field_map, u_buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, v_var, adjacency, v_field_map, v_buffer_map);

        Domain2DUniform* xneg_adj                 = get_adjacent_domain(adjacency, domain, LocationType::XNegative);
        Domain2DUniform* xpos_adj                 = get_adjacent_domain(adjacency, domain, LocationType::XPositive);
        Domain2DUniform* yneg_adj                 = get_adjacent_domain(adjacency, domain, LocationType::YNegative);
        Domain2DUniform* ypos_adj                 = get_adjacent_domain(adjacency, domain, LocationType::YPositive);
        const bool       has_xpos_adj             = xpos_adj != nullptr;
        const bool       has_ypos_adj             = ypos_adj != nullptr;
        const bool       compute_top_right_corner = (has_xpos_adj == has_ypos_adj);

        const double inv_hx_xneg_seam =
            (xneg_adj != nullptr && xneg_adj->hx != hx) ? (1.0 / (0.5 * (hx + xneg_adj->hx))) : inv_hx;
        const double inv_hx_xpos_seam =
            (xpos_adj != nullptr && xpos_adj->hx != hx) ? (1.0 / (0.5 * (hx + xpos_adj->hx))) : inv_hx;
        const double inv_hy_yneg_seam =
            (yneg_adj != nullptr && yneg_adj->hy != hy) ? (1.0 / (0.5 * (hy + yneg_adj->hy))) : inv_hy;
        const double inv_hy_ypos_seam =
            (ypos_adj != nullptr && ypos_adj->hy != hy) ? (1.0 / (0.5 * (hy + ypos_adj->hy))) : inv_hy;

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;

        auto get_u = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(
                i, j, nx, ny, u, u_xneg_buffer, u_xpos_buffer, u_yneg_buffer, u_ypos_buffer, u_xpos_yneg_corner);
        };
        auto get_v = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(
                i, j, nx, ny, v, v_xneg_buffer, v_xpos_buffer, v_yneg_buffer, v_ypos_buffer, v_xneg_ypos_corner);
        };

        auto eval_normal = [&](int i, int j) {
            const double mu_cen = 0.25 * (mu(i, j) + mu(i + 1, j) + mu(i, j + 1) + mu(i + 1, j + 1));
            const double u_r    = (i < nx - 1) ? u(i + 1, j) : u_xpos_buffer[j];
            const double v_t    = (j < ny - 1) ? v(i, j + 1) : v_ypos_buffer[i];
            tau_xx(i, j)        = 2.0 * mu_cen * (u_r - u(i, j)) * inv_hx;
            tau_yy(i, j)        = 2.0 * mu_cen * (v_t - v(i, j)) * inv_hy;
        };

        auto eval_shear = [&](int i, int j) {
            const double inv_hy_du = (j == 0) ? inv_hy_yneg_seam : ((j == ny) ? inv_hy_ypos_seam : inv_hy);
            const double inv_hx_dv = (i == 0) ? inv_hx_xneg_seam : ((i == nx) ? inv_hx_xpos_seam : inv_hx);
            const double du_dy     = (get_u(i, j) - get_u(i, j - 1)) * inv_hy_du;
            const double dv_dx     = (get_v(i, j) - get_v(i - 1, j)) * inv_hx_dv;
            tau_xy(i, j)           = mu(i, j) * (du_dy + dv_dx);
        };

        if (nx < 4 || ny < 4)
        {
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    eval_normal(i, j);
            for (int i = 0; i <= nx; ++i)
            {
                const int j_end = (i == nx && !compute_top_right_corner) ? ny : (ny + 1);
                for (int j = 0; j < j_end; ++j)
                    eval_shear(i, j);
            }
            continue;
        }

        // Normal stresses on columns i in {0, nx-2, nx-1} and rows j in {0, ny-2, ny-1},
        // and shear stress on node columns i in {0, 1, nx-1, nx} and rows j in {0, 1, ny-1, ny}.
        // All four index sets are strictly disjoint and executed in one OpenMP region per domain.
#ifdef _OPENMP
#pragma omp parallel if (nx + ny >= 512)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int j = 0; j < ny; ++j)
            {
                eval_normal(0, j);
                eval_normal(nx - 2, j);
                eval_normal(nx - 1, j);
            }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int i = 1; i < nx - 2; ++i)
            {
                eval_normal(i, 0);
                eval_normal(i, ny - 2);
                eval_normal(i, ny - 1);
            }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int j = 0; j <= ny; ++j)
            {
                eval_shear(0, j);
                eval_shear(1, j);
                eval_shear(nx - 1, j);
                if (j < ny || compute_top_right_corner)
                    eval_shear(nx, j);
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 2; i < nx - 1; ++i)
            {
                eval_shear(i, 0);
                eval_shear(i, 1);
                eval_shear(i, ny - 1);
                eval_shear(i, ny);
            }
        }
    }
}

void ConcatNSSolver2D::euler_conv_diff_inner_nonnewton()
{
    for (auto& domain : domains)
    {
        field2& u      = *u_field_map[domain];
        field2& v      = *v_field_map[domain];
        field2& p      = *p_field_map[domain];
        field2& tau_xx = *tau_xx_field_map[domain];
        field2& tau_yy = *tau_yy_field_map[domain];
        field2& tau_xy = *tau_xy_field_map[domain];

        field2& u_temp = *u_temp_field_map[domain];
        field2& v_temp = *v_temp_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        // u (interior only; boundaries handled in euler_conv_diff_outer)
        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                double conv_x =
                    u(i + 1, j) * (u(i + 1, j) + 2.0 * u(i, j)) - u(i - 1, j) * (u(i - 1, j) + 2.0 * u(i, j));
                double conv_y = (u(i, j) + u(i, j + 1)) * (v(i - 1, j + 1) + v(i, j + 1)) -
                                (u(i, j - 1) + u(i, j)) * (v(i - 1, j) + v(i, j));

                // Non-Newtonian Diffusion: div(tau)
                // For u-momentum: d(tau_xx)/dx + d(tau_xy)/dy
                // u(i, j) is at xneg face of cell (i, j)
                // tau_xx is at center. d(tau_xx)/dx approx (tau_xx(i, j) - tau_xx(i-1, j)) / hx
                // tau_xy is at node. d(tau_xy)/dy approx (tau_xy(i, j+1) - tau_xy(i, j)) / hy
                // Note: tau_xy(i, j) is at node (i, j) which is yneg-xneg of cell (i, j)
                //       tau_xy(i, j+1) is at node (i, j+1) which is ypos-xneg of cell (i, j)
                //       So this matches the location of u(i, j) which is xneg face center.

                double diff_x = (tau_xx(i, j) - tau_xx(i - 1, j)) / hx;
                double diff_y = (tau_xy(i, j + 1) - tau_xy(i, j)) / hy;
                double diff   = diff_x + diff_y;

                //? if 1/Re needed in non-newtonian case?
                u_temp(i, j) = u(i, j) - dt * (0.25 / hx * conv_x + 0.25 / hy * conv_y - diff);
            }
        }

        // v
        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                double conv_x = (v(i, j) + v(i + 1, j)) * (u(i + 1, j - 1) + u(i + 1, j)) -
                                (v(i - 1, j) + v(i, j)) * (u(i, j - 1) + u(i, j));
                double conv_y =
                    v(i, j + 1) * (v(i, j + 1) + 2.0 * v(i, j)) - v(i, j - 1) * (v(i, j - 1) + 2.0 * v(i, j));

                // Non-Newtonian Diffusion: div(tau)
                // For v-momentum: d(tau_xy)/dx + d(tau_yy)/dy
                // v(i, j) is at yneg face of cell (i, j)
                // tau_xy is at node. d(tau_xy)/dx approx (tau_xy(i+1, j) - tau_xy(i, j)) / hx
                // tau_yy is at center. d(tau_yy)/dy approx (tau_yy(i, j) - tau_yy(i, j-1)) / hy
                // Note: tau_xy(i, j) is at node (i, j) which is yneg-xneg of cell (i, j)
                //       tau_xy(i+1, j) is at node (i+1, j) which is yneg-xpos of cell (i, j)
                //       So this matches the location of v(i, j) which is yneg face center.

                double diff_x = (tau_xy(i + 1, j) - tau_xy(i, j)) / hx;
                double diff_y = (tau_yy(i, j) - tau_yy(i, j - 1)) / hy;
                double diff   = diff_x + diff_y;

                v_temp(i, j) = v(i, j) - dt * (0.25 / hx * conv_x + 0.25 / hy * conv_y - diff);
            }
        }
    }
}

void ConcatNSSolver2D::euler_conv_diff_outer_nonnewton()
{
    for (auto& domain : domains)
    {
        field2& u      = *u_field_map[domain];
        field2& v      = *v_field_map[domain];
        field2& u_temp = *u_temp_field_map[domain];
        field2& v_temp = *v_temp_field_map[domain];
        field2& tau_xx = *tau_xx_field_map[domain];
        field2& tau_yy = *tau_yy_field_map[domain];
        field2& tau_xy = *tau_xy_field_map[domain];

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

        double* tau_xx_xneg_buffer = tau_xx_buffer_map[domain][LocationType::XNegative];
        double* tau_yy_yneg_buffer = tau_yy_buffer_map[domain][LocationType::YNegative];

        const auto   u_corner_it        = xpos_yneg_corner_map.find(domain);
        const double u_xpos_yneg_corner = (u_corner_it != xpos_yneg_corner_map.end()) ? u_corner_it->second : 0.0;
        const auto   v_corner_it        = xneg_ypos_corner_map.find(domain);
        const double v_xneg_ypos_corner = (v_corner_it != xneg_ypos_corner_map.end()) ? v_corner_it->second : 0.0;

        const bool u_xneg_adjacented =
            u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented;
        const bool v_yneg_adjacented =
            v_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented;

        Domain2DUniform* xneg_adj     = get_adjacent_domain(adjacency, domain, LocationType::XNegative);
        Domain2DUniform* xpos_adj     = get_adjacent_domain(adjacency, domain, LocationType::XPositive);
        Domain2DUniform* yneg_adj     = get_adjacent_domain(adjacency, domain, LocationType::YNegative);
        Domain2DUniform* ypos_adj     = get_adjacent_domain(adjacency, domain, LocationType::YPositive);
        const double     hx_xneg_adj  = (xneg_adj != nullptr) ? xneg_adj->hx : hx;
        const double     hx_xpos_adj  = (xpos_adj != nullptr) ? xpos_adj->hx : hx;
        const double     hy_yneg_adj  = (yneg_adj != nullptr) ? yneg_adj->hy : hy;
        const double     hy_ypos_adj  = (ypos_adj != nullptr) ? ypos_adj->hy : hy;
        const double     hx_xneg_seam = (hx_xneg_adj == hx) ? hx : (0.5 * (hx + hx_xneg_adj));
        const double     hy_yneg_seam = (hy_yneg_adj == hy) ? hy : (0.5 * (hy + hy_yneg_adj));

        int nx = domain->get_nx();
        int ny = domain->get_ny();

        // TODO revisit corner closure around mu(nx, ny) / last-cell stress reconstruction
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

            // Non-Newtonian Diffusion
            double diff_x, diff_y;

            // diff_x = (tau_xx(i, j) - tau_xx(i-1, j)) / hx_cv
            // If i=0, tau_xx(-1, j) is needed.
            double t_xx_curr = tau_xx(i, j);
            double t_xx_prev = (i == 0) ? tau_xx_xneg_buffer[j] : tau_xx(i - 1, j);

            diff_x = (t_xx_curr - t_xx_prev) / hx_cv;

            // diff_y = (tau_xy(i, j+1) - tau_xy(i, j)) / hy
            // tau_xy indices are valid.
            diff_y = (tau_xy(i, j + 1) - tau_xy(i, j)) / hy;

            double diff = diff_x + diff_y;

            u_temp(i, j) = u(i, j) - dt * (conv_x_term + conv_y_term - diff);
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

            // Non-Newtonian Diffusion
            double diff_x, diff_y;

            // diff_x = (tau_xy(i+1, j) - tau_xy(i, j)) / hx
            // tau_xy indices are valid.
            diff_x = (tau_xy(i + 1, j) - tau_xy(i, j)) / hx;

            // diff_y = (tau_yy(i, j) - tau_yy(i, j-1)) / hy_cv
            // If j=0, tau_yy(i, -1) is needed.
            double t_yy_curr = tau_yy(i, j);
            double t_yy_prev = (j == 0) ? tau_yy_yneg_buffer[i] : tau_yy(i, j - 1);
            diff_y           = (t_yy_curr - t_yy_prev) / hy_cv;

            double diff = diff_x + diff_y;

            v_temp(i, j) = v(i, j) - dt * (conv_x_term + conv_y_term - diff);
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

void ConcatNSSolver2D::multistep_conv_diff_nonnewton(double c0,
                                                     double c1,
                                                     double c2,
                                                     double d0,
                                                     double d1,
                                                     bool   use_mhd_general,
                                                     bool   use_bz0_mhd)
{
    const bool is_ab3 = (time_scheme == TimeScheme2D::AB3_AB2);
    const bool has_h1 = (time_history_count >= 1);
    const bool has_h2 = (is_ab3 && time_history_count >= 2);
    const bool use_p  = incremental_pressure;
    const int  p1     = is_ab3 ? conv_slot_p1 : 0;
    const int  p2     = is_ab3 ? (1 - conv_slot_p1) : 0;

    bool   use_bz0_inline_u  = false;
    bool   use_bz0_inline_v  = false;
    bool   use_bz0_jz        = false;
    double bz0_inline_coef_u = 0.0;
    double bz0_inline_coef_v = 0.0;
    double bz0_coef_u        = 0.0;
    double bz0_coef_v        = 0.0;
    if (use_bz0_mhd)
    {
        const double mhd_bx = mhd_module->getBx();
        const double mhd_by = mhd_module->getBy();
        const double mhd_ha = mhd_module->getHa();
        const double mhd_re = mhd_module->getRe();
        if (mhd_re == 0.0)
            throw std::runtime_error("ConcatNSSolver2D::multistep_conv_diff_nonnewton: MHD Re is zero");
        const double accel_coef = (mhd_ha * mhd_ha) / mhd_re;
        if (mhd_bx == 0.0 && mhd_by != 0.0)
        {
            use_bz0_inline_u  = true;
            bz0_inline_coef_u = -0.25 * accel_coef * mhd_by * mhd_by;
        }
        else if (mhd_by == 0.0 && mhd_bx != 0.0)
        {
            use_bz0_inline_v  = true;
            bz0_inline_coef_v = -0.25 * accel_coef * mhd_bx * mhd_bx;
        }
        else if (mhd_bx != 0.0 && mhd_by != 0.0)
        {
            use_bz0_jz = true;
            bz0_coef_u = mhd_module->getBzZeroLorentzCoefU();
            bz0_coef_v = mhd_module->getBzZeroLorentzCoefV();
        }
    }
    const bool has_bz0_jz_u = use_bz0_jz && (bz0_coef_u != 0.0);
    const bool has_bz0_jz_v = use_bz0_jz && (bz0_coef_v != 0.0);
    const bool hot_ab3_inc  = (is_ab3 && has_h2 && use_p && !use_mhd_general && !use_bz0_jz);

    for (auto* domain : domains)
    {
        field2&       u      = *u_field_map.at(domain);
        field2&       v      = *v_field_map.at(domain);
        field2&       u_temp = *u_temp_field_map.at(domain);
        field2&       v_temp = *v_temp_field_map.at(domain);
        const field2& tau_xx = *tau_xx_field_map.at(domain);
        const field2& tau_yy = *tau_yy_field_map.at(domain);
        const field2& tau_xy = *tau_xy_field_map.at(domain);

        const int nx = u.get_nx();
        const int ny = u.get_ny();
        if (nx < 2 || ny < 2)
            throw std::runtime_error("ConcatNSSolver2D::multistep_conv_diff_nonnewton: domain grid must be at least 2x2");

        const double hx         = domain->hx;
        const double hy         = domain->hy;
        const double inv_hx     = 1.0 / hx;
        const double inv_hy     = 1.0 / hy;
        const double qtr_inv_hx = 0.25 * inv_hx;
        const double qtr_inv_hy = 0.25 * inv_hy;

        const size_t ny_sz      = static_cast<size_t>(ny);
        const size_t row_stride = ny_sz * 3u;
        const size_t off_p1     = static_cast<size_t>(p1) * ny_sz;
        const size_t off_p2     = static_cast<size_t>(p2) * ny_sz;
        const size_t off_d      = 2u * ny_sz;
        double*      hu_base    = hist_u_map.at(domain).data();
        double*      hv_base    = hist_v_map.at(domain).data();

        const field2* p_mid       = use_p ? p_phys_mid_map.at(domain).get() : nullptr;
        const field2* jz_field    = (has_bz0_jz_u || has_bz0_jz_v) ? mhd_module->getJzField(domain) : nullptr;
        const double* jz_xneg_buf = has_bz0_jz_u ? mhd_module->getJzXNegBuffer(domain) : nullptr;
        const double* jz_yneg_buf = has_bz0_jz_v ? mhd_module->getJzYNegBuffer(domain) : nullptr;

        const bool u_xneg_adjacented =
            u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented;
        const bool v_yneg_adjacented =
            v_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented;

        const double* p_mid_xneg_buf =
            (use_p && u_xneg_adjacented) ? p_phys_mid_buffer_map.at(domain).at(LocationType::XNegative).data() : nullptr;
        const double* p_mid_yneg_buf =
            (use_p && v_yneg_adjacented) ? p_phys_mid_buffer_map.at(domain).at(LocationType::YNegative).data() : nullptr;
        Domain2DUniform* xneg_adj = get_adjacent_domain(adjacency, domain, LocationType::XNegative);
        Domain2DUniform* xpos_adj = get_adjacent_domain(adjacency, domain, LocationType::XPositive);
        Domain2DUniform* yneg_adj = get_adjacent_domain(adjacency, domain, LocationType::YNegative);
        Domain2DUniform* ypos_adj = get_adjacent_domain(adjacency, domain, LocationType::YPositive);
        const double     hx_xneg_adj = (u_xneg_adjacented && xneg_adj != nullptr) ? xneg_adj->hx : hx;
        const double     hx_xpos_adj = (xpos_adj != nullptr) ? xpos_adj->hx : hx;
        const double     hy_yneg_adj = (v_yneg_adjacented && yneg_adj != nullptr) ? yneg_adj->hy : hy;
        const double     hy_ypos_adj = (ypos_adj != nullptr) ? ypos_adj->hy : hy;
        const double     inv_hx_xneg_seam =
            (hx_xneg_adj == hx) ? inv_hx : (1.0 / (0.5 * (hx + hx_xneg_adj)));
        const double inv_hy_yneg_seam =
            (hy_yneg_adj == hy) ? inv_hy : (1.0 / (0.5 * (hy + hy_yneg_adj)));
        const double w_jz_xneg_prev = (hx_xneg_adj == hx) ? 0.5 : (hx / (hx + hx_xneg_adj));
        const double w_jz_xneg_curr = (hx_xneg_adj == hx) ? 0.5 : (hx_xneg_adj / (hx + hx_xneg_adj));
        const double w_jz_yneg_prev = (hy_yneg_adj == hy) ? 0.5 : (hy / (hy + hy_yneg_adj));
        const double w_jz_yneg_curr = (hy_yneg_adj == hy) ? 0.5 : (hy_yneg_adj / (hy + hy_yneg_adj));

        if (hot_ab3_inc)
        {
            // Unit-stride row-packed SoA SIMD hot path with L1d j-tiling (JB=128),
            // 2D (i, j_tile) OpenMP load balancing, and exact inline interior div(tau)
            // directly from u, v, mu (eliminating interior tau_xx/tau_yy/tau_xy traffic).
            const field2& mu      = *mu_field_map.at(domain);
            const double* u_base  = u.value;
            const double* v_base  = v.value;
            const double* mu_base = mu.value;
            const double* pm_base = p_mid->value;
            double*       ut_base = u_temp.value;
            double*       vt_base = v_temp.value;
            const size_t  ny_node = static_cast<size_t>(ny + 1);
            const int     n_rows  = nx - 2;
            const int     j_len   = ny - 2;
            constexpr int JB      = 128;
            const int     n_tiles = (j_len + JB - 1) / JB;
            const int     n_tasks = n_rows * n_tiles;

            OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
            for (int task = 0; task < n_tasks; ++task)
            {
                const int    i      = (task / n_tiles) + 1;
                const int    tile   = task % n_tiles;
                const int    j_beg  = 1 + tile * JB;
                const int    j_end  = std::min(ny - 1, j_beg + JB);
                const size_t off_im = static_cast<size_t>(i - 1) * ny_sz;
                const size_t off_i  = static_cast<size_t>(i) * ny_sz;
                const size_t off_ip = static_cast<size_t>(i + 1) * ny_sz;
                const size_t mu_im  = static_cast<size_t>(i - 1) * ny_node;
                const size_t mu_i   = static_cast<size_t>(i) * ny_node;
                const size_t mu_ip  = static_cast<size_t>(i + 1) * ny_node;
                double*      hu_row = hu_base + static_cast<size_t>(i) * row_stride;
                double*      hv_row = hv_base + static_cast<size_t>(i) * row_stride;
                ab3_ab2_ipc_u_row(j_beg,
                                  j_end,
                                  c0,
                                  c1,
                                  c2,
                                  d0,
                                  d1,
                                  dt,
                                  inv_hx,
                                  inv_hy,
                                  qtr_inv_hx,
                                  qtr_inv_hy,
                                  use_bz0_inline_u,
                                  bz0_inline_coef_u,
                                  u_base + off_im,
                                  u_base + off_i,
                                  u_base + off_ip,
                                  v_base + off_im,
                                  v_base + off_i,
                                  mu_base + mu_im,
                                  mu_base + mu_i,
                                  mu_base + mu_ip,
                                  pm_base + off_im,
                                  pm_base + off_i,
                                  hu_row + off_p1,
                                  hu_row + off_p2,
                                  hu_row + off_d,
                                  ut_base + off_i);
                ab3_ab2_ipc_v_row(j_beg,
                                  j_end,
                                  c0,
                                  c1,
                                  c2,
                                  d0,
                                  d1,
                                  dt,
                                  inv_hx,
                                  inv_hy,
                                  qtr_inv_hx,
                                  qtr_inv_hy,
                                  use_bz0_inline_v,
                                  bz0_inline_coef_v,
                                  v_base + off_im,
                                  v_base + off_i,
                                  v_base + off_ip,
                                  u_base + off_i,
                                  u_base + off_ip,
                                  mu_base + mu_i,
                                  mu_base + mu_ip,
                                  pm_base + off_i,
                                  hv_row + off_p1,
                                  hv_row + off_p2,
                                  hv_row + off_d,
                                  vt_base + off_i);
            }
        }
        else
        {
            // General path (startup steps 1-2, AB2, noninc, oblique in-plane B, or Bz != 0 MHD)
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
                    const double u_xm = u(i - 1, j);
                    const double u_xp = u(i + 1, j);
                    const double conv_x = u_xp * (u_xp + 2.0 * u_ij) - u_xm * (u_xm + 2.0 * u_ij);
                    const double conv_y = (u_ij + u(i, j + 1)) * (v(i - 1, j + 1) + v(i, j + 1)) -
                                          (u(i, j - 1) + u_ij) * (v(i - 1, j) + v(i, j));
                    const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                    const double diff_visc = (tau_xx(i, j) - tau_xx(i - 1, j)) * inv_hx +
                                             (tau_xy(i, j + 1) - tau_xy(i, j)) * inv_hy;
                    double mhd_accel = 0.0;
                    if (use_bz0_inline_u)
                        mhd_accel = bz0_inline_coef_u * (u_xm + 2.0 * u_ij + u_xp);
                    else if (has_bz0_jz_u)
                        mhd_accel = bz0_coef_u * ((*jz_field)(i - 1, j) + (*jz_field)(i, j));
                    else if (use_mhd_general)
                        mhd_accel = u_temp(i, j);
                    const double diff_now = diff_visc + mhd_accel;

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
                    const double v_ym   = v(i, j - 1);
                    const double v_yp   = v(i, j + 1);
                    const double conv_x = (v_ij + v(i + 1, j)) * (u(i + 1, j - 1) + u(i + 1, j)) -
                                          (v(i - 1, j) + v_ij) * (u(i, j - 1) + u(i, j));
                    const double conv_y   = v_yp * (v_yp + 2.0 * v_ij) - v_ym * (v_ym + 2.0 * v_ij);
                    const double conv_now = -(qtr_inv_hx * conv_x + qtr_inv_hy * conv_y);

                    const double diff_visc = (tau_xy(i + 1, j) - tau_xy(i, j)) * inv_hx +
                                             (tau_yy(i, j) - tau_yy(i, j - 1)) * inv_hy;
                    double mhd_accel = 0.0;
                    if (use_bz0_inline_v)
                        mhd_accel = bz0_inline_coef_v * (v_ym + 2.0 * v_ij + v_yp);
                    else if (has_bz0_jz_v)
                        mhd_accel = bz0_coef_v * ((*jz_field)(i, j - 1) + (*jz_field)(i, j));
                    else if (use_mhd_general)
                        mhd_accel = v_temp(i, j);
                    const double diff_now = diff_visc + mhd_accel;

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
        }

        // 3. Outer boundary faces (each face visited exactly once)
        const double* v_xneg_buffer = v_buffer_map[domain][LocationType::XNegative];
        const double* v_xpos_buffer = v_buffer_map[domain][LocationType::XPositive];
        const double* v_yneg_buffer = v_buffer_map[domain][LocationType::YNegative];
        const double* v_ypos_buffer = v_buffer_map[domain][LocationType::YPositive];

        const double* u_xneg_buffer = u_buffer_map[domain][LocationType::XNegative];
        const double* u_xpos_buffer = u_buffer_map[domain][LocationType::XPositive];
        const double* u_yneg_buffer = u_buffer_map[domain][LocationType::YNegative];
        const double* u_ypos_buffer = u_buffer_map[domain][LocationType::YPositive];

        const double* tau_xx_xneg_buffer = tau_xx_buffer_map[domain][LocationType::XNegative];
        const double* tau_yy_yneg_buffer = tau_yy_buffer_map[domain][LocationType::YNegative];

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

            const double t_xx_prev = (i == 0) ? tau_xx_xneg_buffer[j] : tau_xx(i - 1, j);
            const double inv_hx_cv = (i == 0) ? inv_hx_xneg_seam : inv_hx;
            const double diff_visc = (tau_xx(i, j) - t_xx_prev) * inv_hx_cv + (tau_xy(i, j + 1) - tau_xy(i, j)) * inv_hy;
            double       mhd_accel = 0.0;
            if (use_bz0_inline_u)
            {
                if (i == 0 && hx_xneg_adj != hx)
                    mhd_accel = (2.0 * bz0_inline_coef_u) *
                                (w_jz_xneg_prev * (u_xneg + u_ij) + w_jz_xneg_curr * (u_ij + u_xpos));
                else
                    mhd_accel = bz0_inline_coef_u * (u_xneg + 2.0 * u_ij + u_xpos);
            }
            else if (has_bz0_jz_u)
            {
                const double jz_prev = (i == 0) ? jz_xneg_buf[j] : (*jz_field)(i - 1, j);
                if (i == 0 && hx_xneg_adj != hx)
                    mhd_accel = (2.0 * bz0_coef_u) * (w_jz_xneg_prev * jz_prev + w_jz_xneg_curr * (*jz_field)(i, j));
                else
                    mhd_accel = bz0_coef_u * (jz_prev + (*jz_field)(i, j));
            }
            else if (use_mhd_general)
            {
                mhd_accel = u_temp(i, j);
            }
            const double diff_now = diff_visc + mhd_accel;

            double* hu_row = hu_base + static_cast<size_t>(i) * row_stride;
            double  rhs    = c0 * conv_now + d0 * diff_now;
            if (has_h1)
                rhs += c1 * hu_row[off_p1 + static_cast<size_t>(j)] + d1 * hu_row[off_d + static_cast<size_t>(j)];
            if (has_h2)
                rhs += c2 * hu_row[off_p2 + static_cast<size_t>(j)];
            if (use_p)
            {
                const double p_left = (i == 0) ? p_mid_xneg_buf[j] : (*p_mid)(i - 1, j);
                rhs -= ((*p_mid)(i, j) - p_left) * inv_hx_cv;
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

            const double t_yy_prev = (j == 0) ? tau_yy_yneg_buffer[i] : tau_yy(i, j - 1);
            const double inv_hy_cv = (j == 0) ? inv_hy_yneg_seam : inv_hy;
            const double diff_visc = (tau_xy(i + 1, j) - tau_xy(i, j)) * inv_hx + (tau_yy(i, j) - t_yy_prev) * inv_hy_cv;
            double       mhd_accel = 0.0;
            if (use_bz0_inline_v)
            {
                if (j == 0 && hy_yneg_adj != hy)
                    mhd_accel = (2.0 * bz0_inline_coef_v) *
                                (w_jz_yneg_prev * (v_yneg + v_ij) + w_jz_yneg_curr * (v_ij + v_ypos));
                else
                    mhd_accel = bz0_inline_coef_v * (v_yneg + 2.0 * v_ij + v_ypos);
            }
            else if (has_bz0_jz_v)
            {
                const double jz_prev = (j == 0) ? jz_yneg_buf[i] : (*jz_field)(i, j - 1);
                if (j == 0 && hy_yneg_adj != hy)
                    mhd_accel = (2.0 * bz0_coef_v) * (w_jz_yneg_prev * jz_prev + w_jz_yneg_curr * (*jz_field)(i, j));
                else
                    mhd_accel = bz0_coef_v * (jz_prev + (*jz_field)(i, j));
            }
            else if (use_mhd_general)
            {
                mhd_accel = v_temp(i, j);
            }
            const double diff_now = diff_visc + mhd_accel;

            double* hv_row = hv_base + static_cast<size_t>(i) * row_stride;
            double  rhs    = c0 * conv_now + d0 * diff_now;
            if (has_h1)
                rhs += c1 * hv_row[off_p1 + static_cast<size_t>(j)] + d1 * hv_row[off_d + static_cast<size_t>(j)];
            if (has_h2)
                rhs += c2 * hv_row[off_p2 + static_cast<size_t>(j)];
            if (use_p)
            {
                const double p_down = (j == 0) ? p_mid_yneg_buf[i] : (*p_mid)(i, j - 1);
                rhs -= ((*p_mid)(i, j) - p_down) * inv_hy_cv;
            }

            hv_row[off_p2 + static_cast<size_t>(j)] = conv_now;
            hv_row[off_d + static_cast<size_t>(j)]  = diff_now;
            v_temp(i, j)                            = v_ij + dt * rhs;
        };

        // Disjoint outer u and v faces executed in a single OpenMP parallel region per domain
#ifdef _OPENMP
#pragma omp parallel if (nx + ny >= 512)
#endif
        {
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int j = 0; j < ny; ++j)
            {
                if (u_xneg_adjacented)
                    bound_cal_u(0, j);
                else
                    u_temp(0, j) = u(0, j);
                bound_cal_u(nx - 1, j);
            }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int i = 1; i < nx - 1; ++i)
            {
                bound_cal_u(i, 0);
                bound_cal_u(i, ny - 1);
            }
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (int i = 0; i < nx; ++i)
            {
                if (v_yneg_adjacented)
                    bound_cal_v(i, 0);
                else
                    v_temp(i, 0) = v(i, 0);
                bound_cal_v(i, ny - 1);
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int j = 1; j < ny - 1; ++j)
            {
                bound_cal_v(0, j);
                bound_cal_v(nx - 1, j);
            }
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
