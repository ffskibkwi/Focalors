#include "boundary_2d_utils.h"
#include "io/csv_writer_2d.h"
#include "ns_solver2d.h"

#include <iomanip>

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
            for (int i = 0; i < nx; i++)
                v(i, 0) -= (p(i, 0) - p_buffer_yneg[i]) / hy;

        if (u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented)
            for (int j = 0; j < ny; j++)
                u(0, j) -= (p(0, j) - p_buffer_xneg[j]) / hx;
    }
}
void ConcatNSSolver2D::normalize_pressure()
{
    if (!isAllNeumannBoundary(*p_var))
        return;

    normalizeRhsForNeumannBc(*p_var, domains, p_field_map);
}
