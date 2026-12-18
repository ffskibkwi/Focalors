#include "ns_solver3d.h"

#include "boundary_2d_utils.h"
#include "boundary_3d_utils.h"

void ConcatNSSolver3D::phys_boundary_update()
{
    static constexpr LocationType u_loc_order[6] = {LocationType::XNegative,
                                                    LocationType::XPositive,
                                                    LocationType::YNegative,
                                                    LocationType::YPositive,
                                                    LocationType::ZNegative,
                                                    LocationType::ZPositive};
    static constexpr LocationType v_loc_order[6] = {LocationType::YNegative,
                                                    LocationType::YPositive,
                                                    LocationType::XNegative,
                                                    LocationType::XPositive,
                                                    LocationType::ZNegative,
                                                    LocationType::ZPositive};
    static constexpr LocationType w_loc_order[6] = {LocationType::ZNegative,
                                                    LocationType::ZPositive,
                                                    LocationType::XNegative,
                                                    LocationType::XPositive,
                                                    LocationType::YNegative,
                                                    LocationType::YPositive};

    for (auto& domain : domains)
    {
        field3& u = *u_field_map[domain];
        field3& v = *v_field_map[domain];
        field3& w = *w_field_map[domain];

        int nx = u.get_nx();
        int ny = u.get_ny();
        int nz = u.get_nz();

        {
            auto& bound_type_map    = u_var->boundary_type_map[domain];
            auto& has_bound_val_map = u_var->has_boundary_value_map[domain];
            auto& bound_val_map     = u_var->boundary_value_map[domain];
            auto& buffer_map        = u_buffer_map[domain];

            for (LocationType loc : u_loc_order)
            {
                auto type_it = bound_type_map.find(loc);
                if (type_it == bound_type_map.end())
                    continue;
                PDEBoundaryType type      = type_it->second;
                field2*         bound_val = has_bound_val_map[loc] ? bound_val_map[loc] : nullptr;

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
                        assign_val_to_buffer(*buffer_map[loc], bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(*buffer_map[loc], u, nx - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(*buffer_map[loc], u, 1);
                }
                else if (loc == LocationType::YNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_y_to_buffer(*buffer_map[loc], u, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(*buffer_map[loc], u, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(*buffer_map[loc], u, ny - 1);
                }
                else if (loc == LocationType::YPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_y_to_buffer(*buffer_map[loc], u, ny - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(*buffer_map[loc], u, ny - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(*buffer_map[loc], u, 0);
                }
                else if (loc == LocationType::ZNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_z_to_buffer(*buffer_map[loc], u, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_z_to_buffer(*buffer_map[loc], u, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_z_to_buffer(*buffer_map[loc], u, nz - 1);
                }
                else if (loc == LocationType::ZPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_z_to_buffer(*buffer_map[loc], u, nz - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_z_to_buffer(*buffer_map[loc], u, nz - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_z_to_buffer(*buffer_map[loc], u, 0);
                }
            }
        }

        {
            auto& bound_type_map    = v_var->boundary_type_map[domain];
            auto& has_bound_val_map = v_var->has_boundary_value_map[domain];
            auto& bound_val_map     = v_var->boundary_value_map[domain];
            auto& buffer_map        = v_buffer_map[domain];

            for (LocationType loc : v_loc_order)
            {
                auto type_it = bound_type_map.find(loc);
                if (type_it == bound_type_map.end())
                    continue;
                PDEBoundaryType type      = type_it->second;
                field2*         bound_val = has_bound_val_map[loc] ? bound_val_map[loc] : nullptr;

                if (loc == LocationType::XNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_x_to_buffer(*buffer_map[loc], v, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(*buffer_map[loc], v, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(*buffer_map[loc], v, nx - 1);
                }
                else if (loc == LocationType::XPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_x_to_buffer(*buffer_map[loc], v, nx - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(*buffer_map[loc], v, nx - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(*buffer_map[loc], v, 0);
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
                        assign_val_to_buffer(*buffer_map[loc], bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(*buffer_map[loc], v, ny - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(*buffer_map[loc], v, 1);
                }
                else if (loc == LocationType::ZNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_z_to_buffer(*buffer_map[loc], v, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_z_to_buffer(*buffer_map[loc], v, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_z_to_buffer(*buffer_map[loc], v, nz - 1);
                }
                else if (loc == LocationType::ZPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_z_to_buffer(*buffer_map[loc], v, nz - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_z_to_buffer(*buffer_map[loc], v, nz - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_z_to_buffer(*buffer_map[loc], v, 0);
                }
            }
        }

        {
            auto& bound_type_map    = w_var->boundary_type_map[domain];
            auto& has_bound_val_map = w_var->has_boundary_value_map[domain];
            auto& bound_val_map     = w_var->boundary_value_map[domain];
            auto& buffer_map        = w_buffer_map[domain];

            for (LocationType loc : w_loc_order)
            {
                auto type_it = bound_type_map.find(loc);
                if (type_it == bound_type_map.end())
                    continue;
                PDEBoundaryType type      = type_it->second;
                field2*         bound_val = has_bound_val_map[loc] ? bound_val_map[loc] : nullptr;

                if (loc == LocationType::XNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_x_to_buffer(*buffer_map[loc], w, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(*buffer_map[loc], w, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(*buffer_map[loc], w, nx - 1);
                }
                else if (loc == LocationType::XPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_x_to_buffer(*buffer_map[loc], w, nx - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_x_to_buffer(*buffer_map[loc], w, nx - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(*buffer_map[loc], w, 0);
                }
                else if (loc == LocationType::YNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_y_to_buffer(*buffer_map[loc], w, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(*buffer_map[loc], w, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(*buffer_map[loc], w, ny - 1);
                }
                else if (loc == LocationType::YPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        mirror_y_to_buffer(*buffer_map[loc], w, ny - 1, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_y_to_buffer(*buffer_map[loc], w, ny - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(*buffer_map[loc], w, 0);
                }
                else if (loc == LocationType::ZNegative)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        assign_z(w, 0, bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_z(w, 1, 0);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_z(w, nz - 1, 0);
                }
                else if (loc == LocationType::ZPositive)
                {
                    if (type == PDEBoundaryType::Dirichlet)
                        assign_val_to_buffer(*buffer_map[loc], bound_val, 0.0);
                    else if (type == PDEBoundaryType::Neumann)
                        copy_z_to_buffer(*buffer_map[loc], w, nz - 1);
                    else if (type == PDEBoundaryType::Periodic)
                        copy_z_to_buffer(*buffer_map[loc], w, 1);
                }
            }
        }

        // Physical outer-corner edge closures for all 6 corner_*_map lines so
        // non-adjacent outer edges stay consistent with adjacent physical face buffers.
        auto is_phys = [](const std::unordered_map<LocationType, PDEBoundaryType>& m, LocationType loc) {
            auto it = m.find(loc);
            return it != m.end() && it->second != PDEBoundaryType::Adjacented && it->second != PDEBoundaryType::Null;
        };

        // u_corner_z: u(nx, -1, k), u_corner_y: u(nx, j, -1)
        {
            auto&   u_types    = u_var->boundary_type_map[domain];
            auto&   u_has_vals = u_var->has_boundary_value_map[domain];
            auto&   u_vals     = u_var->boundary_value_map[domain];
            field2& u_xpos_buf = *u_buffer_map[domain][LocationType::XPositive];

            if (is_phys(u_types, LocationType::XPositive) && is_phys(u_types, LocationType::YNegative))
            {
                const PDEBoundaryType t  = u_types[LocationType::YNegative];
                field2*               bv = u_has_vals[LocationType::YNegative] ? u_vals[LocationType::YNegative] : nullptr;
                for (int k = 0; k < nz; ++k)
                {
                    if (t == PDEBoundaryType::Dirichlet)
                    {
                        const double g = bv ? ((nx >= 2) ? (2.0 * (*bv)(nx - 1, k) - (*bv)(nx - 2, k)) : (*bv)(nx - 1, k))
                                            : 0.0;
                        u_corner_z_map[domain][k] = 2.0 * g - u_xpos_buf(0, k);
                    }
                    else if (t == PDEBoundaryType::Neumann)
                        u_corner_z_map[domain][k] = u_xpos_buf(0, k);
                    else if (t == PDEBoundaryType::Periodic)
                        u_corner_z_map[domain][k] = u_xpos_buf(ny - 1, k);
                }
            }

            if (is_phys(u_types, LocationType::XPositive) && is_phys(u_types, LocationType::ZNegative))
            {
                const PDEBoundaryType t  = u_types[LocationType::ZNegative];
                field2*               bv = u_has_vals[LocationType::ZNegative] ? u_vals[LocationType::ZNegative] : nullptr;
                for (int j = 0; j < ny; ++j)
                {
                    if (t == PDEBoundaryType::Dirichlet)
                    {
                        const double g = bv ? ((nx >= 2) ? (2.0 * (*bv)(nx - 1, j) - (*bv)(nx - 2, j)) : (*bv)(nx - 1, j))
                                            : 0.0;
                        u_corner_y_map[domain][j] = 2.0 * g - u_xpos_buf(j, 0);
                    }
                    else if (t == PDEBoundaryType::Neumann)
                        u_corner_y_map[domain][j] = u_xpos_buf(j, 0);
                    else if (t == PDEBoundaryType::Periodic)
                        u_corner_y_map[domain][j] = u_xpos_buf(j, nz - 1);
                }
            }
        }

        // v_corner_z: v(-1, ny, k), v_corner_x: v(i, ny, -1)
        {
            auto&   v_types    = v_var->boundary_type_map[domain];
            auto&   v_has_vals = v_var->has_boundary_value_map[domain];
            auto&   v_vals     = v_var->boundary_value_map[domain];
            field2& v_ypos_buf = *v_buffer_map[domain][LocationType::YPositive];

            if (is_phys(v_types, LocationType::YPositive) && is_phys(v_types, LocationType::XNegative))
            {
                const PDEBoundaryType t  = v_types[LocationType::XNegative];
                field2*               bv = v_has_vals[LocationType::XNegative] ? v_vals[LocationType::XNegative] : nullptr;
                for (int k = 0; k < nz; ++k)
                {
                    if (t == PDEBoundaryType::Dirichlet)
                    {
                        const double g = bv ? ((ny >= 2) ? (2.0 * (*bv)(ny - 1, k) - (*bv)(ny - 2, k)) : (*bv)(ny - 1, k))
                                            : 0.0;
                        v_corner_z_map[domain][k] = 2.0 * g - v_ypos_buf(0, k);
                    }
                    else if (t == PDEBoundaryType::Neumann)
                        v_corner_z_map[domain][k] = v_ypos_buf(0, k);
                    else if (t == PDEBoundaryType::Periodic)
                        v_corner_z_map[domain][k] = v_ypos_buf(nx - 1, k);
                }
            }

            if (is_phys(v_types, LocationType::YPositive) && is_phys(v_types, LocationType::ZNegative))
            {
                const PDEBoundaryType t  = v_types[LocationType::ZNegative];
                field2*               bv = v_has_vals[LocationType::ZNegative] ? v_vals[LocationType::ZNegative] : nullptr;
                for (int i = 0; i < nx; ++i)
                {
                    if (t == PDEBoundaryType::Dirichlet)
                    {
                        const double g = bv ? ((ny >= 2) ? (2.0 * (*bv)(i, ny - 1) - (*bv)(i, ny - 2)) : (*bv)(i, ny - 1))
                                            : 0.0;
                        v_corner_x_map[domain][i] = 2.0 * g - v_ypos_buf(i, 0);
                    }
                    else if (t == PDEBoundaryType::Neumann)
                        v_corner_x_map[domain][i] = v_ypos_buf(i, 0);
                    else if (t == PDEBoundaryType::Periodic)
                        v_corner_x_map[domain][i] = v_ypos_buf(i, nz - 1);
                }
            }
        }

        // w_corner_y: w(-1, j, nz), w_corner_x: w(i, -1, nz)
        {
            auto&   w_types    = w_var->boundary_type_map[domain];
            auto&   w_has_vals = w_var->has_boundary_value_map[domain];
            auto&   w_vals     = w_var->boundary_value_map[domain];
            field2& w_zpos_buf = *w_buffer_map[domain][LocationType::ZPositive];

            if (is_phys(w_types, LocationType::ZPositive) && is_phys(w_types, LocationType::XNegative))
            {
                const PDEBoundaryType t  = w_types[LocationType::XNegative];
                field2*               bv = w_has_vals[LocationType::XNegative] ? w_vals[LocationType::XNegative] : nullptr;
                for (int j = 0; j < ny; ++j)
                {
                    if (t == PDEBoundaryType::Dirichlet)
                    {
                        const double g = bv ? ((nz >= 2) ? (2.0 * (*bv)(j, nz - 1) - (*bv)(j, nz - 2)) : (*bv)(j, nz - 1))
                                            : 0.0;
                        w_corner_y_map[domain][j] = 2.0 * g - w_zpos_buf(0, j);
                    }
                    else if (t == PDEBoundaryType::Neumann)
                        w_corner_y_map[domain][j] = w_zpos_buf(0, j);
                    else if (t == PDEBoundaryType::Periodic)
                        w_corner_y_map[domain][j] = w_zpos_buf(nx - 1, j);
                }
            }

            if (is_phys(w_types, LocationType::ZPositive) && is_phys(w_types, LocationType::YNegative))
            {
                const PDEBoundaryType t  = w_types[LocationType::YNegative];
                field2*               bv = w_has_vals[LocationType::YNegative] ? w_vals[LocationType::YNegative] : nullptr;
                for (int i = 0; i < nx; ++i)
                {
                    if (t == PDEBoundaryType::Dirichlet)
                    {
                        const double g = bv ? ((nz >= 2) ? (2.0 * (*bv)(i, nz - 1) - (*bv)(i, nz - 2)) : (*bv)(i, nz - 1))
                                            : 0.0;
                        w_corner_x_map[domain][i] = 2.0 * g - w_zpos_buf(i, 0);
                    }
                    else if (t == PDEBoundaryType::Neumann)
                        w_corner_x_map[domain][i] = w_zpos_buf(i, 0);
                    else if (t == PDEBoundaryType::Periodic)
                        w_corner_x_map[domain][i] = w_zpos_buf(i, ny - 1);
                }
            }
        }
    }
}

void ConcatNSSolver3D::nondiag_shared_boundary_update()
{
    // Pass 1: update all shared face buffers across every domain first.
    for (auto& domain : domains)
    {
        for (auto& [loc, type] : u_var->boundary_type_map[domain])
        {
            // While u has adjacented boundary, it means v, w, and p also have adjacented boundary
            if (type == PDEBoundaryType::Adjacented)
            {
                field2& u_buffer = *u_buffer_map[domain][loc];
                field2& v_buffer = *v_buffer_map[domain][loc];
                field2& w_buffer = *w_buffer_map[domain][loc];

                Domain3DUniform* adj_domain = adjacency[domain][loc];
                field3&          adj_u      = *u_field_map[adj_domain];
                field3&          adj_v      = *v_field_map[adj_domain];
                field3&          adj_w      = *w_field_map[adj_domain];
                int              adj_nx     = adj_u.get_nx();
                int              adj_ny     = adj_u.get_ny();
                int              adj_nz     = adj_u.get_nz();
                switch (loc)
                {
                    case LocationType::XNegative:
                        copy_x_to_buffer(u_buffer, adj_u, adj_nx - 1);
                        copy_x_to_buffer(v_buffer, adj_v, adj_nx - 1);
                        copy_x_to_buffer(w_buffer, adj_w, adj_nx - 1);
                        break;
                    case LocationType::XPositive:
                        copy_x_to_buffer(u_buffer, adj_u, 0);
                        copy_x_to_buffer(v_buffer, adj_v, 0);
                        copy_x_to_buffer(w_buffer, adj_w, 0);
                        break;
                    case LocationType::YNegative:
                        copy_y_to_buffer(u_buffer, adj_u, adj_ny - 1);
                        copy_y_to_buffer(v_buffer, adj_v, adj_ny - 1);
                        copy_y_to_buffer(w_buffer, adj_w, adj_ny - 1);
                        break;
                    case LocationType::YPositive:
                        copy_y_to_buffer(u_buffer, adj_u, 0);
                        copy_y_to_buffer(v_buffer, adj_v, 0);
                        copy_y_to_buffer(w_buffer, adj_w, 0);
                        break;
                    case LocationType::ZNegative:
                        copy_z_to_buffer(u_buffer, adj_u, adj_nz - 1);
                        copy_z_to_buffer(v_buffer, adj_v, adj_nz - 1);
                        copy_z_to_buffer(w_buffer, adj_w, adj_nz - 1);
                        break;
                    case LocationType::ZPositive:
                        copy_z_to_buffer(u_buffer, adj_u, 0);
                        copy_z_to_buffer(v_buffer, adj_v, 0);
                        copy_z_to_buffer(w_buffer, adj_w, 0);
                        break;
                    default:
                        throw std::runtime_error("ConcatNSSolver3D: invalid location type");
                }
            }
        }
    }

    // Pass 2: populate shared corner-edge lines now that every neighbor's
    // XPositive/YPositive/ZPositive face buffers are freshly updated.
    for (auto& domain : domains)
    {
        for (auto& [loc, type] : u_var->boundary_type_map[domain])
        {
            if (type != PDEBoundaryType::Adjacented)
                continue;

            Domain3DUniform* adj_domain = adjacency[domain][loc];
            int              adj_nx     = adj_domain->get_nx();
            int              adj_ny     = adj_domain->get_ny();
            int              adj_nz     = adj_domain->get_nz();

            switch (loc)
            {
                case LocationType::XNegative:
                    copy_x_to_buffer(
                        v_corner_z_map[domain], *v_buffer_map[adj_domain][LocationType::YPositive], adj_nx - 1);
                    copy_x_to_buffer(
                        w_corner_y_map[domain], *w_buffer_map[adj_domain][LocationType::ZPositive], adj_nx - 1);
                    break;
                case LocationType::YNegative:
                    copy_x_to_buffer(
                        u_corner_z_map[domain], *u_buffer_map[adj_domain][LocationType::XPositive], adj_ny - 1);
                    copy_y_to_buffer(
                        w_corner_x_map[domain], *w_buffer_map[adj_domain][LocationType::ZPositive], adj_ny - 1);
                    break;
                case LocationType::ZNegative:
                    copy_y_to_buffer(
                        u_corner_y_map[domain], *u_buffer_map[adj_domain][LocationType::XPositive], adj_nz - 1);
                    copy_y_to_buffer(
                        v_corner_x_map[domain], *v_buffer_map[adj_domain][LocationType::YPositive], adj_nz - 1);
                    break;
                default:
                    break;
            }
        }
    }
}

void ConcatNSSolver3D::diag_shared_boundary_update()
{
    for (auto& domain : domains)
    {
        field3& u = *u_field_map[domain];

        int nx = u.get_nx();
        int ny = u.get_ny();
        int nz = u.get_nz();

        for (auto& [loc, type] : u_var->boundary_type_map[domain])
        {
            // While u has adjacented boundary, it means v and p also have adjacented boundary
            if (type == PDEBoundaryType::Adjacented)
            {
                Domain3DUniform* adj_domain         = adjacency[domain][loc];
                auto&            adj_bound_type_map = u_var->boundary_type_map[adj_domain];

                // Project to xy

                if (loc == LocationType::XNegative)
                {
                    if (adj_bound_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::YNegative];
                        field2&          diag_buffer  = *u_buffer_map[diag_domain][LocationType::XPositive];
                        field2&          local_buffer = *u_buffer_map[domain][LocationType::YNegative];

                        copy_src_x_to_buffer_x(local_buffer, diag_buffer, diag_domain->get_ny() - 1, 0);
                    }
                    if (adj_bound_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::YPositive];
                        field2&          diag_buffer  = *u_buffer_map[diag_domain][LocationType::XPositive];
                        field2&          local_buffer = *u_buffer_map[domain][LocationType::YPositive];

                        copy_src_x_to_buffer_x(local_buffer, diag_buffer, 0, 0);
                    }
                }
                else if (loc == LocationType::XPositive)
                {
                    if (adj_bound_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain = adjacency[adj_domain][LocationType::YNegative];
                        auto&            diag_u      = *u_field_map[diag_domain];

                        copy_z_to_buffer(u_corner_z_map[domain], diag_u, 0, diag_domain->get_ny() - 1);
                    }
                    else if (u_var->boundary_type_map[domain][LocationType::YNegative] != PDEBoundaryType::Adjacented)
                    {
                        copy_x_to_buffer(u_corner_z_map[domain], *u_buffer_map[adj_domain][LocationType::YNegative], 0);
                    }
                }
                else if (loc == LocationType::YNegative)
                {
                    if (adj_bound_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::XNegative];
                        field2&          diag_buffer  = *v_buffer_map[diag_domain][LocationType::YPositive];
                        field2&          local_buffer = *v_buffer_map[domain][LocationType::XNegative];

                        copy_src_x_to_buffer_x(local_buffer, diag_buffer, diag_domain->get_nx() - 1, 0);
                    }
                    if (adj_bound_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::XPositive];
                        field2&          diag_buffer  = *v_buffer_map[diag_domain][LocationType::YPositive];
                        field2&          local_buffer = *v_buffer_map[domain][LocationType::XPositive];

                        copy_src_x_to_buffer_x(local_buffer, diag_buffer, 0, 0);
                    }
                }
                else if (loc == LocationType::YPositive)
                {
                    if (adj_bound_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain = adjacency[adj_domain][LocationType::XNegative];
                        auto&            diag_v      = *v_field_map[diag_domain];

                        copy_z_to_buffer(v_corner_z_map[domain], diag_v, diag_domain->get_nx() - 1, 0);
                    }
                    else if (v_var->boundary_type_map[domain][LocationType::XNegative] != PDEBoundaryType::Adjacented)
                    {
                        copy_x_to_buffer(v_corner_z_map[domain], *v_buffer_map[adj_domain][LocationType::XNegative], 0);
                    }
                }

                // Project to xz

                if (loc == LocationType::XNegative)
                {
                    if (adj_bound_type_map[LocationType::ZNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::ZNegative];
                        field2&          diag_buffer  = *u_buffer_map[diag_domain][LocationType::XPositive];
                        field2&          local_buffer = *u_buffer_map[domain][LocationType::ZNegative];

                        copy_src_y_to_buffer_x(local_buffer, diag_buffer, diag_domain->get_nz() - 1, 0);
                    }
                    if (adj_bound_type_map[LocationType::ZPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::ZPositive];
                        field2&          diag_buffer  = *u_buffer_map[diag_domain][LocationType::XPositive];
                        field2&          local_buffer = *u_buffer_map[domain][LocationType::ZPositive];

                        copy_src_y_to_buffer_x(local_buffer, diag_buffer, 0, 0);
                    }
                }
                else if (loc == LocationType::XPositive)
                {
                    if (adj_bound_type_map[LocationType::ZNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain = adjacency[adj_domain][LocationType::ZNegative];
                        auto&            diag_u      = *u_field_map[diag_domain];

                        copy_y_to_buffer(u_corner_y_map[domain], diag_u, 0, diag_domain->get_nz() - 1);
                    }
                    else if (u_var->boundary_type_map[domain][LocationType::ZNegative] != PDEBoundaryType::Adjacented)
                    {
                        copy_x_to_buffer(u_corner_y_map[domain], *u_buffer_map[adj_domain][LocationType::ZNegative], 0);
                    }
                }
                else if (loc == LocationType::ZNegative)
                {
                    if (adj_bound_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::XNegative];
                        field2&          diag_buffer  = *w_buffer_map[diag_domain][LocationType::ZPositive];
                        field2&          local_buffer = *w_buffer_map[domain][LocationType::XNegative];

                        copy_src_x_to_buffer_y(local_buffer, diag_buffer, diag_domain->get_nx() - 1, 0);
                    }
                    if (adj_bound_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::XPositive];
                        field2&          diag_buffer  = *w_buffer_map[diag_domain][LocationType::ZPositive];
                        field2&          local_buffer = *w_buffer_map[domain][LocationType::XPositive];

                        copy_src_x_to_buffer_y(local_buffer, diag_buffer, 0, 0);
                    }
                }
                else if (loc == LocationType::ZPositive)
                {
                    if (adj_bound_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain = adjacency[adj_domain][LocationType::XNegative];
                        auto&            diag_w      = *w_field_map[diag_domain];

                        copy_y_to_buffer(w_corner_y_map[domain], diag_w, diag_domain->get_nx() - 1, 0);
                    }
                    else if (w_var->boundary_type_map[domain][LocationType::XNegative] != PDEBoundaryType::Adjacented)
                    {
                        copy_y_to_buffer(w_corner_y_map[domain], *w_buffer_map[adj_domain][LocationType::XNegative], 0);
                    }
                }

                // Project to yz

                if (loc == LocationType::YNegative)
                {
                    if (adj_bound_type_map[LocationType::ZNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::ZNegative];
                        field2&          diag_buffer  = *v_buffer_map[diag_domain][LocationType::YPositive];
                        field2&          local_buffer = *v_buffer_map[domain][LocationType::ZNegative];

                        copy_src_y_to_buffer_y(local_buffer, diag_buffer, diag_domain->get_nz() - 1, 0);
                    }
                    if (adj_bound_type_map[LocationType::ZPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::ZPositive];
                        field2&          diag_buffer  = *v_buffer_map[diag_domain][LocationType::YPositive];
                        field2&          local_buffer = *v_buffer_map[domain][LocationType::ZPositive];

                        copy_src_y_to_buffer_y(local_buffer, diag_buffer, 0, 0);
                    }
                }
                else if (loc == LocationType::YPositive)
                {
                    if (adj_bound_type_map[LocationType::ZNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain = adjacency[adj_domain][LocationType::ZNegative];
                        auto&            diag_v      = *v_field_map[diag_domain];

                        copy_x_to_buffer(v_corner_x_map[domain], diag_v, 0, diag_domain->get_nz() - 1);
                    }
                    else if (v_var->boundary_type_map[domain][LocationType::ZNegative] != PDEBoundaryType::Adjacented)
                    {
                        copy_y_to_buffer(v_corner_x_map[domain], *v_buffer_map[adj_domain][LocationType::ZNegative], 0);
                    }
                }
                else if (loc == LocationType::ZNegative)
                {
                    if (adj_bound_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::YNegative];
                        field2&          diag_buffer  = *w_buffer_map[diag_domain][LocationType::ZPositive];
                        field2&          local_buffer = *w_buffer_map[domain][LocationType::YNegative];

                        copy_src_y_to_buffer_y(local_buffer, diag_buffer, diag_domain->get_ny() - 1, 0);
                    }
                    if (adj_bound_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain  = adjacency[adj_domain][LocationType::YPositive];
                        field2&          diag_buffer  = *w_buffer_map[diag_domain][LocationType::ZPositive];
                        field2&          local_buffer = *w_buffer_map[domain][LocationType::YPositive];

                        copy_src_y_to_buffer_y(local_buffer, diag_buffer, 0, 0);
                    }
                }
                else if (loc == LocationType::ZPositive)
                {
                    if (adj_bound_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    {
                        Domain3DUniform* diag_domain = adjacency[adj_domain][LocationType::YNegative];
                        auto&            diag_w      = *w_field_map[diag_domain];

                        copy_x_to_buffer(w_corner_x_map[domain], diag_w, diag_domain->get_ny() - 1, 0);
                    }
                    else if (w_var->boundary_type_map[domain][LocationType::YNegative] != PDEBoundaryType::Adjacented)
                    {
                        copy_y_to_buffer(w_corner_x_map[domain], *w_buffer_map[adj_domain][LocationType::YNegative], 0);
                    }
                }
            }
        }
    }
}