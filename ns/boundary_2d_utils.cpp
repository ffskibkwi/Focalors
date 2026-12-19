#include "boundary_2d_utils.h"
#include <stdexcept>
#include <utility>

void assign_x(field2& f, int dest, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int j = 0; j < f.get_ny(); j++)
            f(dest, j) = val_ptr[j];
    }
    else
    {
        for (int j = 0; j < f.get_ny(); j++)
            f(dest, j) = val_default;
    }
}

void assign_y(field2& f, int dest, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int i = 0; i < f.get_nx(); i++)
            f(i, dest) = val_ptr[i];
    }
    else
    {
        for (int i = 0; i < f.get_nx(); i++)
            f(i, dest) = val_default;
    }
}

void copy_x(field2& f, int src, int dest)
{
    for (int j = 0; j < f.get_ny(); j++)
        f(dest, j) = f(src, j);
}

void copy_y(field2& f, int src, int dest)
{
    for (int i = 0; i < f.get_nx(); i++)
        f(i, dest) = f(i, src);
}

void mirror_x(field2& f, int src, int dest, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int j = 0; j < f.get_ny(); j++)
            f(dest, j) = 2.0 * val_ptr[j] - f(src, j);
    }
    else
    {
        for (int j = 0; j < f.get_ny(); j++)
            f(dest, j) = 2.0 * val_default - f(src, j);
    }
}

void mirror_y(field2& f, int src, int dest, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int i = 0; i < f.get_nx(); i++)
            f(i, dest) = 2.0 * val_ptr[i] - f(i, src);
    }
    else
    {
        for (int i = 0; i < f.get_nx(); i++)
            f(i, dest) = 2.0 * val_default - f(i, src);
    }
}

void assign_val_to_buffer(double* buffer, int length, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int i = 0; i < length; i++)
            buffer[i] = val_ptr[i];
    }
    else
    {
        for (int i = 0; i < length; i++)
            buffer[i] = val_default;
    }
}

void copy_x_to_buffer(double* buffer, field2& f, int src)
{
    for (int j = 0; j < f.get_ny(); j++)
        buffer[j] = f(src, j);
}

void copy_y_to_buffer(double* buffer, field2& f, int src)
{
    for (int i = 0; i < f.get_nx(); i++)
        buffer[i] = f(i, src);
}

void copy_src_x_to_buffer_x(field2& buffer, field2& f, int src, int dest)
{
    for (int j = 0; j < f.get_ny(); j++)
        buffer(dest, j) = f(src, j);
}

void copy_src_y_to_buffer_y(field2& buffer, field2& f, int src, int dest)
{
    for (int i = 0; i < f.get_nx(); i++)
        buffer(i, dest) = f(i, src);
}

void copy_src_x_to_buffer_y(field2& buffer, field2& f, int src, int dest)
{
    for (int j = 0; j < f.get_ny(); j++)
        buffer(j, dest) = f(src, j);
}

void copy_src_y_to_buffer_x(field2& buffer, field2& f, int src, int dest)
{
    for (int i = 0; i < f.get_nx(); i++)
        buffer(dest, i) = f(i, src);
}

void mirror_x_to_buffer(double* buffer, field2& f, int src, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int j = 0; j < f.get_ny(); j++)
            buffer[j] = 2.0 * val_ptr[j] - f(src, j);
    }
    else
    {
        for (int j = 0; j < f.get_ny(); j++)
            buffer[j] = 2.0 * val_default - f(src, j);
    }
}

void mirror_y_to_buffer(double* buffer, field2& f, int src, double* val_ptr, double val_default)
{
    if (val_ptr)
    {
        for (int i = 0; i < f.get_nx(); i++)
            buffer[i] = 2.0 * val_ptr[i] - f(i, src);
    }
    else
    {
        for (int i = 0; i < f.get_nx(); i++)
            buffer[i] = 2.0 * val_default - f(i, src);
    }
}

void neumann_x_to_buffer(double* buffer, field2& f, int src, double* q_ptr, double q_default, double hx, double sign)
{
    if (q_ptr)
    {
        for (int j = 0; j < f.get_ny(); j++)
            buffer[j] = f(src, j) + sign * q_ptr[j] * hx;
    }
    else
    {
        for (int j = 0; j < f.get_ny(); j++)
            buffer[j] = f(src, j) + sign * q_default * hx;
    }
}

void neumann_y_to_buffer(double* buffer, field2& f, int src, double* q_ptr, double q_default, double hy, double sign)
{
    if (q_ptr)
    {
        for (int i = 0; i < f.get_nx(); i++)
            buffer[i] = f(i, src) + sign * q_ptr[i] * hy;
    }
    else
    {
        for (int i = 0; i < f.get_nx(); i++)
            buffer[i] = f(i, src) + sign * q_default * hy;
    }
}

// Swap underlying data pointers for two same-typed fields.
// Requires identical storage size; only swaps the data pointer without touching shape/metadata.
void swap_field_data(field2& a, field2& b)
{
    if (a.get_size_n() != b.get_size_n())
        throw std::runtime_error("swap_field_data(field2): size mismatch");
    std::swap(a.value, b.value);
}

bool isAllNeumannBoundary(const Variable2D& var)
{
    if (var.geometry == nullptr)
        return false;

    const LocationType locs[4] = {
        LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive};

    for (auto* domain : var.geometry->domains)
    {
        const auto dom_it = var.boundary_type_map.find(domain);
        if (dom_it == var.boundary_type_map.end())
            return false;

        const auto& loc_map = dom_it->second;
        for (const auto loc : locs)
        {
            PDEBoundaryType type = PDEBoundaryType::Null;
            if (const auto loc_it = loc_map.find(loc); loc_it != loc_map.end())
                type = loc_it->second;

            if (type == PDEBoundaryType::Adjacented)
                continue;
            if (type == PDEBoundaryType::Neumann || type == PDEBoundaryType::Periodic)
                continue;
            return false;
        }
    }

    return true;
}

double normalizeRhsForNeumannBc(const Variable2D&                                    var,
                                const std::vector<Domain2DUniform*>&                 domains,
                                const std::unordered_map<Domain2DUniform*, field2*>& fieldMap)
{
    auto requireField = [&](Domain2DUniform* domain) -> field2& {
        const auto it = fieldMap.find(domain);
        if (it == fieldMap.end() || it->second == nullptr)
            throw std::runtime_error("normalizeRhsForNeumannBc: fieldMap missing entry for domain");
        return *it->second;
    };

    bool   uniform_cell_area = true;
    double ref_cell_area     = 0.0;
    bool   has_ref_area      = false;
    for (auto* domain : domains)
    {
        const double area = domain->get_hx() * domain->get_hy();
        if (!has_ref_area)
        {
            ref_cell_area = area;
            has_ref_area  = true;
        }
        else if (area != ref_cell_area)
        {
            uniform_cell_area = false;
            break;
        }
    }

    double total_sum  = 0.0;
    double total_area = 0.0;
    size_t total_size = 0;
    for (auto* domain : domains)
    {
        field2& f = requireField(domain);
        if (uniform_cell_area)
        {
            total_sum += f.sum();
            total_size += static_cast<size_t>(f.get_size_n());
        }
        else
        {
            const double cell_area = domain->get_hx() * domain->get_hy();
            total_sum += f.sum() * cell_area;
            total_area += static_cast<double>(f.get_size_n()) * cell_area;
        }
    }

    if (uniform_cell_area ? (total_size == 0) : (total_area == 0.0))
        return 0.0;

    // For pure Neumann Poisson problems, the finite-volume solvability condition is:
    //   sum_D (hx_D * hy_D) * sum(RHS_D + Neumann_bc_D) == 0
    // (discrete orthogonality to the constant nullspace of the symmetric FV operator).
    // When all domains share identical cell area, the cell area cancels identically.
    double bc_sum = 0.0;
    for (auto* domain : domains)
    {
        const int    nx = domain->get_nx();
        const int    ny = domain->get_ny();
        const double hx = domain->get_hx();
        const double hy = domain->get_hy();

        const auto& type_map = var.boundary_type_map.at(domain);

        const auto  dom_buf_it  = var.buffer_map.find(domain);
        const auto* buf_map_ptr = dom_buf_it == var.buffer_map.end() ? nullptr : &dom_buf_it->second;

        auto requireBoundaryBufferPtr = [&](LocationType loc) -> const double* {
            if (buf_map_ptr == nullptr)
                throw std::runtime_error("normalizeRhsForNeumannBc: buffer_map missing for domain");
            const auto it = buf_map_ptr->find(loc);
            if (it == buf_map_ptr->end() || it->second == nullptr)
                throw std::runtime_error("normalizeRhsForNeumannBc: buffer_map missing entry for Neumann bc");
            return it->second;
        };

        auto sum_or_default = [](const double* arr, int n, double def_val) -> double {
            if (arr == nullptr)
                return def_val * static_cast<double>(n);
            double s = 0.0;
            for (int i = 0; i < n; ++i)
                s += arr[i];
            return s;
        };

        const auto xneg_type = type_map.at(LocationType::XNegative);
        const auto xpos_type = type_map.at(LocationType::XPositive);
        const auto yneg_type = type_map.at(LocationType::YNegative);
        const auto up_type   = type_map.at(LocationType::YPositive);

        // Neumann contributions follow PoissonSolver2D::boundary_assembly() sign conventions.
        if (uniform_cell_area)
        {
            if (xneg_type == PDEBoundaryType::Neumann)
            {
                bc_sum += sum_or_default(requireBoundaryBufferPtr(LocationType::XNegative), ny, 0.0) / hx;
            }
            if (xpos_type == PDEBoundaryType::Neumann)
            {
                bc_sum -= sum_or_default(requireBoundaryBufferPtr(LocationType::XPositive), ny, 0.0) / hx;
            }
            if (yneg_type == PDEBoundaryType::Neumann)
            {
                bc_sum += sum_or_default(requireBoundaryBufferPtr(LocationType::YNegative), nx, 0.0) / hy;
            }
            if (up_type == PDEBoundaryType::Neumann)
            {
                bc_sum -= sum_or_default(requireBoundaryBufferPtr(LocationType::YPositive), nx, 0.0) / hy;
            }
        }
        else
        {
            // Area-weighted flux: (1/hx)*(hx*hy) = hy for X-faces, (1/hy)*(hx*hy) = hx for Y-faces.
            if (xneg_type == PDEBoundaryType::Neumann)
            {
                bc_sum += sum_or_default(requireBoundaryBufferPtr(LocationType::XNegative), ny, 0.0) * hy;
            }
            if (xpos_type == PDEBoundaryType::Neumann)
            {
                bc_sum -= sum_or_default(requireBoundaryBufferPtr(LocationType::XPositive), ny, 0.0) * hy;
            }
            if (yneg_type == PDEBoundaryType::Neumann)
            {
                bc_sum += sum_or_default(requireBoundaryBufferPtr(LocationType::YNegative), nx, 0.0) * hx;
            }
            if (up_type == PDEBoundaryType::Neumann)
            {
                bc_sum -= sum_or_default(requireBoundaryBufferPtr(LocationType::YPositive), nx, 0.0) * hx;
            }
        }
    }

    const double mean =
        uniform_cell_area ? ((total_sum + bc_sum) / static_cast<double>(total_size)) : ((total_sum + bc_sum) / total_area);

    for (auto* domain : domains)
    {
        field2& f  = requireField(domain);
        int     nx = f.get_nx();
        int     ny = f.get_ny();
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j)
                f(i, j) -= mean;
    }

    return mean;
}

// get_u_with_boundary / get_v_with_boundary are defined inline in boundary_2d_utils.h

namespace
{
    using AdjacencyMap2D = std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>>;

    Domain2DUniform* get_adj_domain_or_null(const AdjacencyMap2D& adjacency, Domain2DUniform* domain, LocationType loc)
    {
        if (domain == nullptr)
            return nullptr;
        const auto dom_it = adjacency.find(domain);
        if (dom_it == adjacency.end())
            return nullptr;
        const auto loc_it = dom_it->second.find(loc);
        return (loc_it != dom_it->second.end()) ? loc_it->second : nullptr;
    }

    PDEBoundaryType get_bc_type_or_null(const Variable2D* var, Domain2DUniform* domain, LocationType loc)
    {
        const auto dom_it = var->boundary_type_map.find(domain);
        if (dom_it == var->boundary_type_map.end())
            return PDEBoundaryType::Null;
        const auto loc_it = dom_it->second.find(loc);
        return (loc_it != dom_it->second.end()) ? loc_it->second : PDEBoundaryType::Null;
    }

    double extrapolate_dirichlet_corner_value(const Variable2D* var, Domain2DUniform* domain, LocationType loc, int count)
    {
        const auto has_dom_it = var->has_boundary_value_map.find(domain);
        if (has_dom_it == var->has_boundary_value_map.end())
            return 0.0;
        const auto has_loc_it = has_dom_it->second.find(loc);
        if (has_loc_it == has_dom_it->second.end() || !has_loc_it->second)
            return 0.0;

        const double* values = var->boundary_value_map.at(domain).at(loc);
        if (values == nullptr || count <= 0)
            return 0.0;
        return (count >= 2) ? (2.0 * values[count - 1] - values[count - 2]) : values[count - 1];
    }
} // namespace

double resolve_u_xpos_ypos_corner(
    Domain2DUniform*                                                                               domain,
    const Variable2D*                                                                              u_var,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>>& adjacency,
    const std::unordered_map<Domain2DUniform*, field2*>&                                           u_field_map,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>>&         u_buffer_map)
{
    Domain2DUniform* ypos_adj = get_adj_domain_or_null(adjacency, domain, LocationType::YPositive);
    if (ypos_adj != nullptr)
        return u_buffer_map.at(ypos_adj).at(LocationType::XPositive)[0];

    Domain2DUniform* xpos_adj = get_adj_domain_or_null(adjacency, domain, LocationType::XPositive);
    if (xpos_adj != nullptr)
    {
        Domain2DUniform* diag_up = get_adj_domain_or_null(adjacency, xpos_adj, LocationType::YPositive);
        if (diag_up != nullptr)
            return (*u_field_map.at(diag_up))(0, 0);
        return u_buffer_map.at(xpos_adj).at(LocationType::YPositive)[0];
    }

    const int             nx            = domain->get_nx();
    const int             ny            = domain->get_ny();
    const double*         u_xpos_buffer = u_buffer_map.at(domain).at(LocationType::XPositive);
    const PDEBoundaryType ypos_type     = get_bc_type_or_null(u_var, domain, LocationType::YPositive);
    if (ypos_type == PDEBoundaryType::Dirichlet)
    {
        const double g_corner = extrapolate_dirichlet_corner_value(u_var, domain, LocationType::YPositive, nx);
        return 2.0 * g_corner - u_xpos_buffer[ny - 1];
    }
    if (ypos_type == PDEBoundaryType::Periodic)
        return u_xpos_buffer[0];
    return u_xpos_buffer[ny - 1];
}

double resolve_v_xpos_ypos_corner(
    Domain2DUniform*                                                                               domain,
    const Variable2D*                                                                              v_var,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>>& adjacency,
    const std::unordered_map<Domain2DUniform*, field2*>&                                           v_field_map,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>>&         v_buffer_map)
{
    Domain2DUniform* xpos_adj = get_adj_domain_or_null(adjacency, domain, LocationType::XPositive);
    if (xpos_adj != nullptr)
        return v_buffer_map.at(xpos_adj).at(LocationType::YPositive)[0];

    Domain2DUniform* ypos_adj = get_adj_domain_or_null(adjacency, domain, LocationType::YPositive);
    if (ypos_adj != nullptr)
    {
        Domain2DUniform* diag_right = get_adj_domain_or_null(adjacency, ypos_adj, LocationType::XPositive);
        if (diag_right != nullptr)
            return (*v_field_map.at(diag_right))(0, 0);
        return v_buffer_map.at(ypos_adj).at(LocationType::XPositive)[0];
    }

    const int             nx            = domain->get_nx();
    const int             ny            = domain->get_ny();
    const double*         v_ypos_buffer = v_buffer_map.at(domain).at(LocationType::YPositive);
    const PDEBoundaryType xpos_type     = get_bc_type_or_null(v_var, domain, LocationType::XPositive);
    if (xpos_type == PDEBoundaryType::Dirichlet)
    {
        const double g_corner = extrapolate_dirichlet_corner_value(v_var, domain, LocationType::XPositive, ny);
        return 2.0 * g_corner - v_ypos_buffer[nx - 1];
    }
    if (xpos_type == PDEBoundaryType::Periodic)
        return v_ypos_buffer[0];
    return v_ypos_buffer[nx - 1];
}

double get_scalar_with_boundary(int             i,
                                int             j,
                                int             nx,
                                int             ny,
                                const field2&   f,
                                double*         xneg_buffer,
                                double*         yneg_buffer,
                                double          hx,
                                double          hy,
                                PDEBoundaryType xpos_bc_type,
                                double*         xpos_bc_val,
                                double          xpos_bc_default,
                                PDEBoundaryType up_bc_type,
                                double*         up_bc_val,
                                double          up_bc_default)
{
    if (i >= 0 && i < nx && j >= 0 && j < ny)
        return f(i, j);

    auto clamp_i = [nx](int idx) -> int {
        if (idx < 0)
            return 0;
        if (idx >= nx)
            return nx - 1;
        return idx;
    };
    auto clamp_j = [ny](int idx) -> int {
        if (idx < 0)
            return 0;
        if (idx >= ny)
            return ny - 1;
        return idx;
    };

    if (i < 0)
    {
        const int jj = clamp_j(j);
        return xneg_buffer ? xneg_buffer[jj] : f(0, jj);
    }
    if (j < 0)
    {
        const int ii = clamp_i(i);
        return yneg_buffer ? yneg_buffer[ii] : f(ii, 0);
    }

    if (i >= nx)
    {
        const int jj = clamp_j(j);
        if (xpos_bc_type == PDEBoundaryType::Dirichlet)
        {
            const double g = xpos_bc_val ? xpos_bc_val[jj] : xpos_bc_default;
            return 2.0 * g - f(nx - 1, jj);
        }
        if (xpos_bc_type == PDEBoundaryType::Neumann)
        {
            const double q = xpos_bc_val ? xpos_bc_val[jj] : xpos_bc_default;
            return f(nx - 1, jj) + q * hx;
        }
        return f(nx - 1, jj);
    }

    // j >= ny
    const int ii = clamp_i(i);
    if (up_bc_type == PDEBoundaryType::Dirichlet)
    {
        const double g = up_bc_val ? up_bc_val[ii] : up_bc_default;
        return 2.0 * g - f(ii, ny - 1);
    }
    if (up_bc_type == PDEBoundaryType::Neumann)
    {
        const double q = up_bc_val ? up_bc_val[ii] : up_bc_default;
        return f(ii, ny - 1) + q * hy;
    }
    return f(ii, ny - 1);
}
