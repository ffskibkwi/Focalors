#include "ns_solver2d.h"

#include "boundary_2d_utils.h"

#include <array>

void ConcatNSSolver2D::phys_boundary_update()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];

        int nx = u.get_nx();
        int ny = u.get_ny();

        {
            auto& bound_type_map    = u_var->boundary_type_map[domain];
            auto& has_bound_val_map = u_var->has_boundary_value_map[domain];
            auto& bound_val_map     = u_var->boundary_value_map[domain];
            auto& buffer_map        = u_buffer_map[domain];

            // Update XNegative first because it writes directly into u(0, j),
            // which YNegative/YPositive boundary buffer reconstructions read.
            const std::array<LocationType, 4> u_loc_order = {LocationType::XNegative,
                                                             LocationType::XPositive,
                                                             LocationType::YNegative,
                                                             LocationType::YPositive};
            for (LocationType loc : u_loc_order)
            {
                const auto type_it = bound_type_map.find(loc);
                if (type_it == bound_type_map.end())
                    continue;
                const PDEBoundaryType type      = type_it->second;
                auto                  bound_val = has_bound_val_map[loc] ? bound_val_map[loc] : nullptr;

                if (loc == LocationType::XNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        assign_x(u, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x(u, 1, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x(u, nx - 1, 0);
                }
                else if (loc == LocationType::XPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        assign_val_to_buffer(buffer_map[loc], ny, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(buffer_map[loc], u, nx - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(buffer_map[loc], u, 1);
                }
                else if (loc == LocationType::YNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_y_to_buffer(buffer_map[loc], u, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(buffer_map[loc], u, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(buffer_map[loc], u, ny - 1);
                }
                else if (loc == LocationType::YPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_y_to_buffer(buffer_map[loc], u, ny - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(buffer_map[loc], u, ny - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(buffer_map[loc], u, 0);
                }
            }
        }

        {
            auto& bound_type_map    = v_var->boundary_type_map[domain];
            auto& has_bound_val_map = v_var->has_boundary_value_map[domain];
            auto& bound_val_map     = v_var->boundary_value_map[domain];
            auto& buffer_map        = v_buffer_map[domain];

            // Update YNegative first because it writes directly into v(i, 0),
            // which XNegative/XPositive boundary buffer reconstructions read.
            const std::array<LocationType, 4> v_loc_order = {LocationType::YNegative,
                                                             LocationType::YPositive,
                                                             LocationType::XNegative,
                                                             LocationType::XPositive};
            for (LocationType loc : v_loc_order)
            {
                const auto type_it = bound_type_map.find(loc);
                if (type_it == bound_type_map.end())
                    continue;
                const PDEBoundaryType type      = type_it->second;
                auto                  bound_val = has_bound_val_map[loc] ? bound_val_map[loc] : nullptr;

                if (loc == LocationType::XNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_x_to_buffer(buffer_map[loc], v, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(buffer_map[loc], v, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(buffer_map[loc], v, nx - 1);
                }
                else if (loc == LocationType::XPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_x_to_buffer(buffer_map[loc], v, nx - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(buffer_map[loc], v, nx - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(buffer_map[loc], v, 0);
                }
                else if (loc == LocationType::YNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        assign_y(v, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y(v, 1, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y(v, ny - 1, 0);
                }
                else if (loc == LocationType::YPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        assign_val_to_buffer(buffer_map[loc], nx, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(buffer_map[loc], v, ny - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(buffer_map[loc], v, 1);
                }
            }
        }

        // Physical outer-corner closure for u(nx, -1) and v(-1, ny) so they stay
        // consistent with their adjacent physical boundary buffers (e.g. Dirichlet mirror).
        {
            auto& u_types        = u_var->boundary_type_map[domain];
            auto& u_has_vals     = u_var->has_boundary_value_map[domain];
            auto& u_vals         = u_var->boundary_value_map[domain];
            auto& u_bufs         = u_buffer_map[domain];
            auto  u_xpos_type_it = u_types.find(LocationType::XPositive);
            auto  u_yneg_type_it = u_types.find(LocationType::YNegative);
            if (u_xpos_type_it != u_types.end() && u_yneg_type_it != u_types.end() &&
                u_xpos_type_it->second != PDEBoundaryType::Adjacented &&
                u_yneg_type_it->second != PDEBoundaryType::Adjacented)
            {
                const double* u_xpos_buf = u_bufs[LocationType::XPositive];
                if (u_yneg_type_it->second == PDEBoundaryType::Dirichlet)
                {
                    double g_corner = 0.0;
                    if (u_has_vals[LocationType::YNegative] && u_vals[LocationType::YNegative] != nullptr)
                    {
                        const double* bv = u_vals[LocationType::YNegative];
                        g_corner         = (nx >= 2) ? (2.0 * bv[nx - 1] - bv[nx - 2]) : bv[nx - 1];
                    }
                    xpos_yneg_corner_map[domain] = 2.0 * g_corner - u_xpos_buf[0];
                }
                else if (u_yneg_type_it->second == PDEBoundaryType::Neumann)
                {
                    xpos_yneg_corner_map[domain] = u_xpos_buf[0];
                }
                else if (u_yneg_type_it->second == PDEBoundaryType::Periodic)
                {
                    xpos_yneg_corner_map[domain] = u_xpos_buf[ny - 1];
                }
            }

            auto& v_types        = v_var->boundary_type_map[domain];
            auto& v_has_vals     = v_var->has_boundary_value_map[domain];
            auto& v_vals         = v_var->boundary_value_map[domain];
            auto& v_bufs         = v_buffer_map[domain];
            auto  v_xneg_type_it = v_types.find(LocationType::XNegative);
            auto  v_ypos_type_it = v_types.find(LocationType::YPositive);
            if (v_xneg_type_it != v_types.end() && v_ypos_type_it != v_types.end() &&
                v_xneg_type_it->second != PDEBoundaryType::Adjacented &&
                v_ypos_type_it->second != PDEBoundaryType::Adjacented)
            {
                const double* v_ypos_buf = v_bufs[LocationType::YPositive];
                if (v_xneg_type_it->second == PDEBoundaryType::Dirichlet)
                {
                    double g_corner = 0.0;
                    if (v_has_vals[LocationType::XNegative] && v_vals[LocationType::XNegative] != nullptr)
                    {
                        const double* bv = v_vals[LocationType::XNegative];
                        g_corner         = (ny >= 2) ? (2.0 * bv[ny - 1] - bv[ny - 2]) : bv[ny - 1];
                    }
                    xneg_ypos_corner_map[domain] = 2.0 * g_corner - v_ypos_buf[0];
                }
                else if (v_xneg_type_it->second == PDEBoundaryType::Neumann)
                {
                    xneg_ypos_corner_map[domain] = v_ypos_buf[0];
                }
                else if (v_xneg_type_it->second == PDEBoundaryType::Periodic)
                {
                    xneg_ypos_corner_map[domain] = v_ypos_buf[nx - 1];
                }
            }
        }
    }
}

void ConcatNSSolver2D::nondiag_shared_boundary_update()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];
        field2& v = *v_field_map[domain];
        field2& p = *p_field_map[domain];

        int nx = u.get_nx();
        int ny = u.get_ny();

        for (auto& [loc, type] : u_var->boundary_type_map[domain])
        {
            // While u has adjacented boundary, it means v and p also have adjacented boundary
            if (type == PDEBoundaryType::Adjacented)
            {
                double* u_buffer = u_buffer_map[domain][loc];
                double* v_buffer = v_buffer_map[domain][loc];

                Domain2DUniform* adj_domain = adjacency[domain][loc];
                field2&          adj_u      = *u_field_map[adj_domain];
                field2&          adj_v      = *v_field_map[adj_domain];
                int              adj_nx     = adj_u.get_nx();
                int              adj_ny     = adj_u.get_ny();
                switch (loc)
                {
                    case LocationType::XNegative:
                        copy_x_to_buffer(u_buffer, adj_u, adj_nx - 1);
                        copy_x_to_buffer(v_buffer, adj_v, adj_nx - 1);
                        break;
                    case LocationType::XPositive:
                        copy_x_to_buffer(u_buffer, adj_u, 0);
                        copy_x_to_buffer(v_buffer, adj_v, 0);
                        break;
                    case LocationType::YNegative:
                        copy_y_to_buffer(u_buffer, adj_u, adj_ny - 1);
                        copy_y_to_buffer(v_buffer, adj_v, adj_ny - 1);
                        break;
                    case LocationType::YPositive:
                        copy_y_to_buffer(u_buffer, adj_u, 0);
                        copy_y_to_buffer(v_buffer, adj_v, 0);
                        break;
                    default:
                        throw std::runtime_error("ConcatNSSolver2D: invalid location type");
                }
            }
        }
    }

    // These staggered corners read a neighbor's orthogonal buffer, not its
    // field. Refresh every face first so no corner sees the previous time step
    // when its neighbor appears later in domains.
    for (auto* domain : domains)
    {
        for (const auto& [loc, type] : u_var->boundary_type_map[domain])
        {
            if (type != PDEBoundaryType::Adjacented)
                continue;
            auto* adj_domain = adjacency[domain][loc];
            if (loc == LocationType::XNegative)
                xneg_ypos_corner_map[domain] =
                    v_buffer_map[adj_domain][LocationType::YPositive][adj_domain->get_nx() - 1];
            else if (loc == LocationType::YNegative)
                xpos_yneg_corner_map[domain] =
                    u_buffer_map[adj_domain][LocationType::XPositive][adj_domain->get_ny() - 1];
        }
    }
}

void ConcatNSSolver2D::diag_shared_boundary_update()
{
    for (auto& domain : domains)
    {
        field2& u = *u_field_map[domain];

        int nx = u.get_nx();
        int ny = u.get_ny();

        for (auto& [loc, type] : u_var->boundary_type_map[domain])
        {
            // While u has adjacented boundary, it means v and p also have adjacented boundary
            if (type == PDEBoundaryType::Adjacented)
            {
                Domain2DUniform* adj_domain         = adjacency[domain][loc];
                auto&            adj_bound_type_map = u_var->boundary_type_map[adj_domain];

                if (loc == LocationType::XNegative)
                {
                    if (adj_bound_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain2DUniform* diag_domain  = adjacency[adj_domain][LocationType::YNegative];
                        double*          diag_buffer  = u_buffer_map[diag_domain][LocationType::XPositive];
                        double*          local_buffer = u_buffer_map[domain][LocationType::YNegative];

                        local_buffer[0] = diag_buffer[diag_domain->get_ny() - 1];
                    }
                    if (adj_bound_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain2DUniform* diag_domain  = adjacency[adj_domain][LocationType::YPositive];
                        double*          diag_buffer  = u_buffer_map[diag_domain][LocationType::XPositive];
                        double*          local_buffer = u_buffer_map[domain][LocationType::YPositive];

                        local_buffer[0] = diag_buffer[0];
                    }
                }
                else if (loc == LocationType::XPositive)
                {
                    if (adj_bound_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain2DUniform* diag_domain = adjacency[adj_domain][LocationType::YNegative];
                        auto&            diag_u      = *u_field_map[diag_domain];

                        xpos_yneg_corner_map[domain] = diag_u(0, diag_domain->get_ny() - 1);
                    }
                    else if (u_var->boundary_type_map[domain][LocationType::YNegative] != PDEBoundaryType::Adjacented)
                    {
                        xpos_yneg_corner_map[domain] = u_buffer_map[adj_domain][LocationType::YNegative][0];
                    }
                }
                else if (loc == LocationType::YNegative)
                {
                    if (adj_bound_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain2DUniform* diag_domain  = adjacency[adj_domain][LocationType::XNegative];
                        double*          diag_buffer  = v_buffer_map[diag_domain][LocationType::YPositive];
                        double*          local_buffer = v_buffer_map[domain][LocationType::XNegative];

                        local_buffer[0] = diag_buffer[diag_domain->get_nx() - 1];
                    }
                    if (adj_bound_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain2DUniform* diag_domain  = adjacency[adj_domain][LocationType::XPositive];
                        double*          diag_buffer  = v_buffer_map[diag_domain][LocationType::YPositive];
                        double*          local_buffer = v_buffer_map[domain][LocationType::XPositive];

                        local_buffer[0] = diag_buffer[0];
                    }
                }
                else if (loc == LocationType::YPositive)
                {
                    if (adj_bound_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain2DUniform* diag_domain = adjacency[adj_domain][LocationType::XNegative];
                        auto&            diag_v      = *v_field_map[diag_domain];

                        xneg_ypos_corner_map[domain] = diag_v(diag_domain->get_nx() - 1, 0);
                    }
                    else if (v_var->boundary_type_map[domain][LocationType::XNegative] != PDEBoundaryType::Adjacented)
                    {
                        xneg_ypos_corner_map[domain] = v_buffer_map[adj_domain][LocationType::XNegative][0];
                    }
                }
            }
        }
    }

    neumann_corner_closure_update();
}

void ConcatNSSolver2D::neumann_corner_closure_update()
{
    // Close the two MAC corners that are not stored in the face fields.  A
    // zero-normal-gradient tangential velocity on a symmetry boundary must
    // copy the value already reconstructed on the orthogonal boundary.  This
    // also covers a physical symmetry boundary meeting a shared interface.
    for (auto& domain : domains)
    {
        const auto& u_types = u_var->boundary_type_map[domain];
        const auto& v_types = v_var->boundary_type_map[domain];

        if (v_types.at(LocationType::XNegative) == PDEBoundaryType::Neumann)
            xneg_ypos_corner_map[domain] = v_buffer_map[domain][LocationType::YPositive][0];

        if (u_types.at(LocationType::YNegative) == PDEBoundaryType::Neumann)
            xpos_yneg_corner_map[domain] = u_buffer_map[domain][LocationType::XPositive][0];
    }
}
