#include "boundary_2d_utils.h"
#include "io/csv_writer_2d.h"
#include "ns_solver2d.h"

#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace
{
    inline double seam_face_spacing(double h_self, double h_adj)
    {
        return (h_self == h_adj) ? h_self : (0.5 * (h_self + h_adj));
    }
} // namespace

void ConcatNSSolver2D::velocity_div_inner()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];
        field2& p = *p_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx - 1; i++)
            for (int j = 0; j < ny - 1; j++)
                p(i, j) = (u(i + 1, j) - u(i, j)) / hx + (v(i, j + 1) - v(i, j)) / hy;
    }
}

void ConcatNSSolver2D::velocity_div_outer()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];
        field2& p = *p_field_map[domain];

        double* u_buffer_xpos = u_buffer_map[domain][LocationType::XPositive];
        double* v_buffer_ypos = v_buffer_map[domain][LocationType::YPositive];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        for (int i = 0; i < nx - 1; i++)
            p(i, ny - 1) = (u(i + 1, ny - 1) - u(i, ny - 1)) / hx + (v_buffer_ypos[i] - v(i, ny - 1)) / hy;

        for (int j = 0; j < ny - 1; j++)
            p(nx - 1, j) = (u_buffer_xpos[j] - u(nx - 1, j)) / hx + (v(nx - 1, j + 1) - v(nx - 1, j)) / hy;

        p(nx - 1, ny - 1) =
            (u_buffer_xpos[ny - 1] - u(nx - 1, ny - 1)) / hx + (v_buffer_ypos[nx - 1] - v(nx - 1, ny - 1)) / hy;
    }
}

void ConcatNSSolver2D::pressure_buffer_update()
{
    // Only adjacented boundaries
    for (auto& domain : domains)
    {
        field2& p = *p_field_map[domain];

        int nx = p.get_nx();
        int ny = p.get_ny();

        for (auto& [loc, type] : p_var->boundary_type_map[domain])
        {
            if (type == PDEBoundaryType::Adjacented)
            {
                double* p_buffer = p_buffer_map[domain][loc];

                Domain2DUniform* adj_domain = adjacency[domain][loc];
                field2&          adj_p      = *p_field_map[adj_domain];
                int              adj_nx     = adj_p.get_nx();
                int              adj_ny     = adj_p.get_ny();
                std::string      loc_str;
                switch (loc)
                {
                    case LocationType::XNegative:
                        for (int j = 0; j < ny; j++)
                            p_buffer[j] = adj_p(adj_nx - 1, j);
                        break;
                    case LocationType::YNegative:
                        for (int i = 0; i < nx; i++)
                            p_buffer[i] = adj_p(i, adj_ny - 1);
                        break;
                    default:
                        // For center pressure, only XNegative/YNegative buffers are owned; ignore XPositive/YPositive.
                        break;
                }
            }
        }
    }
}

void ConcatNSSolver2D::add_pressure_gradient()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];
        field2& p = *p_field_map[domain];

        double* p_buffer_yneg = p_buffer_map[domain][LocationType::YNegative];
        double* p_buffer_xneg = p_buffer_map[domain][LocationType::XNegative];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        double hx = domain->hx;
        double hy = domain->hy;

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 1; i < nx; i++)
            for (int j = 0; j < ny; j++)
                u(i, j) -= (p(i, j) - p(i - 1, j)) / hx;

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx; i++)
            for (int j = 1; j < ny; j++)
                v(i, j) -= (p(i, j) - p(i, j - 1)) / hy;

        if (u_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented)
        {
            const double hy_seam = seam_face_spacing(hy, adjacency[domain][LocationType::YNegative]->hy);
            for (int i = 0; i < nx; i++)
                v(i, 0) -= (p(i, 0) - p_buffer_yneg[i]) / hy_seam;
        }

        if (u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented)
        {
            const double hx_seam = seam_face_spacing(hx, adjacency[domain][LocationType::XNegative]->hx);
            for (int j = 0; j < ny; j++)
                u(0, j) -= (p(0, j) - p_buffer_xneg[j]) / hx_seam;
        }
    }
}
void ConcatNSSolver2D::normalize_pressure()
{
    if (!isAllNeumannBoundary(*p_var))
        return;

    normalizeRhsForNeumannBc(*p_var, domains, p_field_map);
}

void ConcatNSSolver2D::ensure_p_phys_storage()
{
    if (!p_phys_mid_map.empty())
        return;

    for (auto* domain : domains)
    {
        const field2& p  = *p_field_map.at(domain);
        const int     nx = p.get_nx();
        const int     ny = p.get_ny();

        auto p_mid = std::make_unique<field2>(nx, ny, p.get_name() + "_phys_mid");
        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j)
                (*p_mid)(i, j) = 0.0;
        p_phys_mid_map[domain] = std::move(p_mid);

        auto& p_types = p_var->boundary_type_map[domain];
        if (p_types[LocationType::XNegative] == PDEBoundaryType::Adjacented)
            p_phys_mid_buffer_map[domain][LocationType::XNegative].assign(static_cast<size_t>(ny), 0.0);
        if (p_types[LocationType::YNegative] == PDEBoundaryType::Adjacented)
            p_phys_mid_buffer_map[domain][LocationType::YNegative].assign(static_cast<size_t>(nx), 0.0);
    }

    has_p_phys_mid_prev = false;
    p_mid_dt_prev       = 0.0;
}

void ConcatNSSolver2D::zero_physical_pressure()
{
    ensure_p_phys_storage();

    for (auto* domain : domains)
    {
        p_phys_mid_map.at(domain)->clear(0.0);
        p_field_map.at(domain)->clear(0.0);
        auto buf_it = p_phys_mid_buffer_map.find(domain);
        if (buf_it != p_phys_mid_buffer_map.end())
        {
            for (auto& [loc, vec] : buf_it->second)
                std::fill(vec.begin(), vec.end(), 0.0);
        }
    }

    pressure_buffer_update();
    has_p_phys_mid_prev = false;
    p_mid_dt_prev       = 0.0;
}

void ConcatNSSolver2D::init_physical_pressure_from_p_var(double scale)
{
    if (!std::isfinite(scale))
        throw std::runtime_error("ConcatNSSolver2D::init_physical_pressure_from_p_var: scale must be finite");

    ensure_p_phys_storage();

    for (auto* domain : domains)
    {
        field2&   p_out = *p_field_map.at(domain);
        field2&   p_mid = *p_phys_mid_map.at(domain);
        const int nx    = p_out.get_nx();
        const int ny    = p_out.get_ny();

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx; ++i)
        {
            for (int j = 0; j < ny; ++j)
            {
                const double val = p_out(i, j) * scale;
                p_mid(i, j)      = val;
                p_out(i, j)      = val;
            }
        }
    }

    update_p_phys_mid_buffers();
    pressure_buffer_update();
    has_p_phys_mid_prev = false;
    p_mid_dt_prev       = 0.0;
}

void ConcatNSSolver2D::update_p_phys_mid_buffers()
{
    for (auto* domain : domains)
    {
        auto buf_dom_it = p_phys_mid_buffer_map.find(domain);
        if (buf_dom_it == p_phys_mid_buffer_map.end())
            continue;

        const field2& p_mid = *p_phys_mid_map.at(domain);
        const int     nx    = p_mid.get_nx();
        const int     ny    = p_mid.get_ny();

        for (auto& [loc, buf] : buf_dom_it->second)
        {
            Domain2DUniform* adj_domain = adjacency[domain][loc];
            const field2&    adj_p      = *p_phys_mid_map.at(adj_domain);
            const int        adj_nx     = adj_p.get_nx();
            const int        adj_ny     = adj_p.get_ny();

            if (loc == LocationType::XNegative)
            {
                for (int j = 0; j < ny; ++j)
                    buf[static_cast<size_t>(j)] = adj_p(adj_nx - 1, j);
            }
            else if (loc == LocationType::YNegative)
            {
                for (int i = 0; i < nx; ++i)
                    buf[static_cast<size_t>(i)] = adj_p(i, adj_ny - 1);
            }
        }
    }
}

void ConcatNSSolver2D::subtract_physical_pressure_gradient(double scale_dt)
{
    for (auto* domain : domains)
    {
        field2&       u     = *u_field_map.at(domain);
        field2&       v     = *v_field_map.at(domain);
        const field2& p_mid = *p_phys_mid_map.at(domain);

        const int    nx       = u.get_nx();
        const int    ny       = u.get_ny();
        const double coef_hx  = scale_dt / domain->hx;
        const double coef_hy  = scale_dt / domain->hy;

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 1; i < nx; ++i)
            for (int j = 0; j < ny; ++j)
                u(i, j) -= coef_hx * (p_mid(i, j) - p_mid(i - 1, j));

        OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
        for (int i = 0; i < nx; ++i)
            for (int j = 1; j < ny; ++j)
                v(i, j) -= coef_hy * (p_mid(i, j) - p_mid(i, j - 1));

        if (v_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented)
        {
            const double* p_yneg       = p_phys_mid_buffer_map.at(domain).at(LocationType::YNegative).data();
            const double  coef_hy_seam = scale_dt / seam_face_spacing(domain->hy, adjacency[domain][LocationType::YNegative]->hy);
            for (int i = 0; i < nx; ++i)
                v(i, 0) -= coef_hy_seam * (p_mid(i, 0) - p_yneg[i]);
        }

        if (u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented)
        {
            const double* p_xneg       = p_phys_mid_buffer_map.at(domain).at(LocationType::XNegative).data();
            const double  coef_hx_seam = scale_dt / seam_face_spacing(domain->hx, adjacency[domain][LocationType::XNegative]->hx);
            for (int j = 0; j < ny; ++j)
                u(0, j) -= coef_hx_seam * (p_mid(0, j) - p_xneg[j]);
        }
    }
}

void ConcatNSSolver2D::run_incremental_pressure_projection(bool extrapolate_to_end)
{
    if (!(dt > 0.0) || !std::isfinite(dt))
        throw std::runtime_error("ConcatNSSolver2D::run_incremental_pressure_projection: dt must be positive finite");

    const double inv_dt        = 1.0 / dt;
    const bool   multi_corr    = (corr_it > 1);
    const bool   all_neumann_p = isAllNeumannBoundary(*p_var);
    const bool   do_extrap     = extrapolate_to_end && has_p_phys_mid_prev && (p_mid_dt_prev > 0.0);
    const double extrap_coef   = do_extrap ? (1.0 / (dt + p_mid_dt_prev)) : 0.0;

    if (multi_corr)
    {
        for (auto* domain : domains)
        {
            if (p_step_delta_map.find(domain) == p_step_delta_map.end())
            {
                const field2& p = *p_field_map.at(domain);
                p_step_delta_map[domain] =
                    std::make_unique<field2>(p.get_nx(), p.get_ny(), p.get_name() + "_step_delta");
            }
            p_step_delta_map.at(domain)->clear(0.0);
        }
    }

    if (!multi_corr && !all_neumann_p)
    {
        // Fast single-pass path (production cross-slot channel with Dirichlet outlet p=0 and corr_it=1)
        velocity_div_inner();
        velocity_div_outer();

        p_solver->solve();

        pressure_buffer_update();

        // Fused pressure-gradient velocity update + physical pressure accumulation in 1 OpenMP region per domain
        for (auto* domain : domains)
        {
            field2&      u      = *u_field_map.at(domain);
            field2&      v      = *v_field_map.at(domain);
            field2&      p_out  = *p_field_map.at(domain);
            field2&      p_mid  = *p_phys_mid_map.at(domain);
            const int    nx     = u.get_nx();
            const int    ny     = u.get_ny();
            const double inv_hx = 1.0 / domain->hx;
            const double inv_hy = 1.0 / domain->hy;

            // Update Adjacented seam faces first (small 1D loops, before p_out is overwritten)
            if (u_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented)
            {
                const double* p_buffer_yneg = p_buffer_map[domain][LocationType::YNegative];
                const double  inv_hy_seam =
                    1.0 / seam_face_spacing(domain->hy, adjacency[domain][LocationType::YNegative]->hy);
                for (int i = 0; i < nx; ++i)
                    v(i, 0) -= (p_out(i, 0) - p_buffer_yneg[i]) * inv_hy_seam;
            }
            if (u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented)
            {
                const double* p_buffer_xneg = p_buffer_map[domain][LocationType::XNegative];
                const double  inv_hx_seam =
                    1.0 / seam_face_spacing(domain->hx, adjacency[domain][LocationType::XNegative]->hx);
                for (int j = 0; j < ny; ++j)
                    u(0, j) -= (p_out(0, j) - p_buffer_xneg[j]) * inv_hx_seam;
            }

            double* __restrict__ u_base  = u.value;
            double* __restrict__ v_base  = v.value;
            double* __restrict__ po_base = p_out.value;
            double* __restrict__ pm_base = p_mid.value;
            const size_t n_tot           = static_cast<size_t>(nx) * static_cast<size_t>(ny);

#ifdef _OPENMP
#pragma omp parallel if (nx * ny >= 32768)
#endif
            {
                // 1. Update u (i>=1) and v (j>=1) together while p_out row i is hot in L1
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int i = 0; i < nx; ++i)
                {
                    const size_t  off_i  = static_cast<size_t>(i) * static_cast<size_t>(ny);
                    const double* __restrict__ po_i = po_base + off_i;
                    double* __restrict__ v_i        = v_base + off_i;
                    if (i >= 1)
                    {
                        const double* __restrict__ po_im = po_base + static_cast<size_t>(i - 1) * static_cast<size_t>(ny);
                        double* __restrict__ u_i         = u_base + off_i;
                        u_i[0] -= (po_i[0] - po_im[0]) * inv_hx;
                        for (int j = 1; j < ny; ++j)
                        {
                            const double pij = po_i[j];
                            u_i[j] -= (pij - po_im[j]) * inv_hx;
                            v_i[j] -= (pij - po_i[j - 1]) * inv_hy;
                        }
                    }
                    else
                    {
                        for (int j = 1; j < ny; ++j)
                            v_i[j] -= (po_i[j] - po_i[j - 1]) * inv_hy;
                    }
                }

                // 2. Accumulate p_phys_mid and write t_{n+1} physical pressure to p_out
                if (do_extrap)
                {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (size_t idx = 0; idx < n_tot; ++idx)
                    {
                        const double dp      = po_base[idx];
                        const double new_mid = pm_base[idx] + dp * inv_dt;
                        pm_base[idx]         = new_mid;
                        po_base[idx]         = new_mid + dp * extrap_coef;
                    }
                }
                else
                {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (size_t idx = 0; idx < n_tot; ++idx)
                    {
                        const double new_mid = pm_base[idx] + po_base[idx] * inv_dt;
                        pm_base[idx]         = new_mid;
                        po_base[idx]         = new_mid;
                    }
                }
            }
        }

        update_p_phys_mid_buffers();
        pressure_buffer_update();
        has_p_phys_mid_prev = true;
        p_mid_dt_prev       = dt;
        return;
    }

    // General path: handles corr_it > 1 and/or pure Neumann/Periodic pressure BCs
    for (int it = 0; it < corr_it; ++it)
    {
        velocity_div_inner();
        velocity_div_outer();

        normalize_pressure();
        p_solver->solve();

        pressure_buffer_update();
        add_pressure_gradient();

        for (auto* domain : domains)
        {
            const field2& delta_p_hat = *p_field_map.at(domain);
            field2&       p_mid       = *p_phys_mid_map.at(domain);
            const int     nx          = p_mid.get_nx();
            const int     ny          = p_mid.get_ny();

            if (multi_corr)
            {
                field2& step_delta = *p_step_delta_map.at(domain);
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; ++i)
                {
                    for (int j = 0; j < ny; ++j)
                    {
                        const double dp = delta_p_hat(i, j);
                        p_mid(i, j) += dp * inv_dt;
                        step_delta(i, j) += dp;
                    }
                }
            }
            else
            {
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        p_mid(i, j) += delta_p_hat(i, j) * inv_dt;
            }
        }

        if (it + 1 < corr_it)
        {
            phys_boundary_update();
            nondiag_shared_boundary_update();
        }
    }

    double delta_mean = 0.0;
    if (all_neumann_p)
    {
        double mid_sum  = 0.0;
        double area_sum = 0.0;
        for (auto* domain : domains)
        {
            const field2& p_mid     = *p_phys_mid_map.at(domain);
            const int     nx        = p_mid.get_nx();
            const int     ny        = p_mid.get_ny();
            const double  cell_area = domain->hx * domain->hy;
            double        local_sum = 0.0;
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    local_sum += p_mid(i, j);
            mid_sum += local_sum * cell_area;
            area_sum += static_cast<double>(nx) * static_cast<double>(ny) * cell_area;
        }
        if (area_sum > 0.0)
        {
            const double mid_mean = mid_sum / area_sum;
            for (auto* domain : domains)
            {
                field2&   p_mid = *p_phys_mid_map.at(domain);
                const int nx    = p_mid.get_nx();
                const int ny    = p_mid.get_ny();
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        p_mid(i, j) -= mid_mean;
            }
        }

        if (do_extrap && area_sum > 0.0)
        {
            double dp_sum = 0.0;
            for (auto* domain : domains)
            {
                const field2& dp_field  = multi_corr ? *p_step_delta_map.at(domain) : *p_field_map.at(domain);
                const int     nx        = dp_field.get_nx();
                const int     ny        = dp_field.get_ny();
                const double  cell_area = domain->hx * domain->hy;
                double        local_sum = 0.0;
                for (int i = 0; i < nx; ++i)
                    for (int j = 0; j < ny; ++j)
                        local_sum += dp_field(i, j);
                dp_sum += local_sum * cell_area;
            }
            delta_mean = dp_sum / area_sum;
        }
    }

    update_p_phys_mid_buffers();

    for (auto* domain : domains)
    {
        field2&       p_out = *p_field_map.at(domain);
        const field2& p_mid = *p_phys_mid_map.at(domain);
        const int     nx    = p_out.get_nx();
        const int     ny    = p_out.get_ny();

        if (do_extrap)
        {
            const field2& dp_field = multi_corr ? *p_step_delta_map.at(domain) : p_out;
            OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    p_out(i, j) = p_mid(i, j) + (dp_field(i, j) - delta_mean) * extrap_coef;
        }
        else
        {
            OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
            for (int i = 0; i < nx; ++i)
                for (int j = 0; j < ny; ++j)
                    p_out(i, j) = p_mid(i, j);
        }
    }

    pressure_buffer_update();
    has_p_phys_mid_prev = true;
    p_mid_dt_prev       = dt;
}
