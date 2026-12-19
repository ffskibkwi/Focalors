#include "ns_solver3d.h"
#include "boundary_3d_utils.h"

ConcatNSSolver3D::ConcatNSSolver3D(Variable3D*            in_u_var,
                                   Variable3D*            in_v_var,
                                   Variable3D*            in_w_var,
                                   Variable3D*            in_p_var,
                                   ConcatPoissonSolver3D* in_p_solver)
    : u_var(in_u_var)
    , v_var(in_v_var)
    , w_var(in_w_var)
    , p_var(in_p_var)
    , p_solver(in_p_solver)
    , u_corner_y_map(u_var->corner_y_map)
    , u_corner_z_map(u_var->corner_z_map)
    , v_corner_x_map(v_var->corner_x_map)
    , v_corner_z_map(v_var->corner_z_map)
    , w_corner_x_map(w_var->corner_x_map)
    , w_corner_y_map(w_var->corner_y_map)
{
    TimeAdvancingConfig& time_cfg    = TimeAdvancingConfig::Get();
    PhysicsConfig&       physics_cfg = PhysicsConfig::Get();

    dt      = time_cfg.dt;
    num_it  = time_cfg.num_iterations;
    corr_it = time_cfg.corr_iter;

    nu = physics_cfg.nu;

    // check u v p share one geometry
    if (u_var->geometry != v_var->geometry || u_var->geometry != w_var->geometry || u_var->geometry != p_var->geometry)
        throw std::runtime_error("ConcatNSSolver3D: u v w p do not share one geometry");

    // geometry double check
    if (u_var->geometry == nullptr)
        throw std::runtime_error("ConcatNSSolver3D: u->geometry is null");
    if (!u_var->geometry->is_checked)
        u_var->geometry->check();
    if (u_var->geometry->tree_root == nullptr || u_var->geometry->tree_map.empty())
        u_var->geometry->solve_prepare();

    domains   = u_var->geometry->domains;
    adjacency = u_var->geometry->adjacency;

    u_field_map = u_var->field_map;
    v_field_map = v_var->field_map;
    w_field_map = w_var->field_map;
    p_field_map = p_var->field_map;

    u_buffer_map = u_var->buffer_map;
    v_buffer_map = v_var->buffer_map;
    w_buffer_map = w_var->buffer_map;
    p_buffer_map = p_var->buffer_map;

    // Construct the temp field for each domain
    for (auto& [domain, field] : u_field_map)
        u_temp_field_map[domain] =
            new field3(field->get_nx(), field->get_ny(), field->get_nz(), field->get_name() + "_temp");
    for (auto& [domain, field] : v_field_map)
        v_temp_field_map[domain] =
            new field3(field->get_nx(), field->get_ny(), field->get_nz(), field->get_name() + "_temp");
    for (auto& [domain, field] : w_field_map)
        w_temp_field_map[domain] =
            new field3(field->get_nx(), field->get_ny(), field->get_nz(), field->get_name() + "_temp");

    // update boundary for first step
    phys_boundary_update();
    nondiag_shared_boundary_update();
    diag_shared_boundary_update();
}

void ConcatNSSolver3D::variable_check()
{
    if (u_var->position_type != VariablePositionType::XFace)
        throw std::runtime_error("ConcatNSSolver3D: u->position_type is not XFace");
    if (v_var->position_type != VariablePositionType::YFace)
        throw std::runtime_error("ConcatNSSolver3D: v->position_type is not YFace");
    if (w_var->position_type != VariablePositionType::ZFace)
        throw std::runtime_error("ConcatNSSolver3D: w->position_type is not ZFace");
    if (p_var->position_type != VariablePositionType::Center)
        throw std::runtime_error("ConcatNSSolver3D: p->position_type is not Center");
}

void ConcatNSSolver3D::solve()
{
    // NS
    euler_conv_diff_inner();
    euler_conv_diff_outer();

    // update boundary for divu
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

    // update boundary at last to ensure other solver get xpos value at boundary
    phys_boundary_update();
    nondiag_shared_boundary_update();
    diag_shared_boundary_update();
}

void ConcatNSSolver3D::euler_conv_diff_inner()
{
    for (auto& domain : domains)
    {
        field3& u = *u_field_map[domain];
        field3& v = *v_field_map[domain];
        field3& w = *w_field_map[domain];
        field3& p = *p_field_map[domain];

        field3& u_temp = *u_temp_field_map[domain];
        field3& v_temp = *v_temp_field_map[domain];
        field3& w_temp = *w_temp_field_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        int    nz = u.get_nz();
        double hx = domain->hx;
        double hy = domain->hy;
        double hz = domain->hz;

        // u (interior only; boundaries handled in euler_conv_diff_outer)
        OPENMP_PARALLEL_FOR()
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                for (int k = 1; k < nz - 1; k++)
                {
                    double conv_x = 0.25 / hx *
                                    (u(i + 1, j, k) * (u(i + 1, j, k) + 2.0 * u(i, j, k)) -
                                     u(i - 1, j, k) * (u(i - 1, j, k) + 2.0 * u(i, j, k)));
                    double conv_y = 0.25 / hy *
                                    ((u(i, j, k) + u(i, j + 1, k)) * (v(i - 1, j + 1, k) + v(i, j + 1, k)) -
                                     (u(i, j - 1, k) + u(i, j, k)) * (v(i - 1, j, k) + v(i, j, k)));
                    double conv_z = 0.25 / hz *
                                    ((u(i, j, k) + u(i, j, k + 1)) * (w(i - 1, j, k + 1) + w(i, j, k + 1)) -
                                     (u(i, j, k - 1) + u(i, j, k)) * (w(i - 1, j, k) + w(i, j, k)));
                    double diffuse_x = nu / hx / hx * (u(i + 1, j, k) - 2.0 * u(i, j, k) + u(i - 1, j, k));
                    double diffuse_y = nu / hy / hy * (u(i, j + 1, k) - 2.0 * u(i, j, k) + u(i, j - 1, k));
                    double diffuse_z = nu / hz / hz * (u(i, j, k + 1) - 2.0 * u(i, j, k) + u(i, j, k - 1));

                    u_temp(i, j, k) = u(i, j, k) - dt * (conv_x + conv_y + conv_z - diffuse_x - diffuse_y - diffuse_z);
                }
            }
        }

        // v
        OPENMP_PARALLEL_FOR()
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                for (int k = 1; k < nz - 1; k++)
                {
                    double conv_x = 0.25 / hx *
                                    ((v(i, j, k) + v(i + 1, j, k)) * (u(i + 1, j - 1, k) + u(i + 1, j, k)) -
                                     (v(i - 1, j, k) + v(i, j, k)) * (u(i, j - 1, k) + u(i, j, k)));
                    double conv_y = 0.25 / hy *
                                    (v(i, j + 1, k) * (v(i, j + 1, k) + 2.0 * v(i, j, k)) -
                                     v(i, j - 1, k) * (v(i, j - 1, k) + 2.0 * v(i, j, k)));
                    double conv_z = 0.25 / hz *
                                    ((v(i, j, k) + v(i, j, k + 1)) * (w(i, j - 1, k + 1) + w(i, j, k + 1)) -
                                     (v(i, j, k - 1) + v(i, j, k)) * (w(i, j - 1, k) + w(i, j, k)));
                    double diffuse_x = nu / hx / hx * (v(i + 1, j, k) - 2.0 * v(i, j, k) + v(i - 1, j, k));
                    double diffuse_y = nu / hy / hy * (v(i, j + 1, k) - 2.0 * v(i, j, k) + v(i, j - 1, k));
                    double diffuse_z = nu / hz / hz * (v(i, j, k + 1) - 2.0 * v(i, j, k) + v(i, j, k - 1));

                    v_temp(i, j, k) = v(i, j, k) - dt * (conv_x + conv_y + conv_z - diffuse_x - diffuse_y - diffuse_z);
                }
            }
        }

        // w
        OPENMP_PARALLEL_FOR()
        for (int i = 1; i < nx - 1; i++)
        {
            for (int j = 1; j < ny - 1; j++)
            {
                for (int k = 1; k < nz - 1; k++)
                {
                    double conv_x = 0.25 / hx *
                                    ((w(i, j, k) + w(i + 1, j, k)) * (u(i + 1, j, k - 1) + u(i + 1, j, k)) -
                                     (w(i - 1, j, k) + w(i, j, k)) * (u(i, j, k - 1) + u(i, j, k)));
                    double conv_y = 0.25 / hy *
                                    ((w(i, j, k) + w(i, j + 1, k)) * (v(i, j + 1, k - 1) + v(i, j + 1, k)) -
                                     (w(i, j - 1, k) + w(i, j, k)) * (v(i, j, k - 1) + v(i, j, k)));
                    double conv_z = 0.25 / hz *
                                    (w(i, j, k + 1) * (w(i, j, k + 1) + 2.0 * w(i, j, k)) -
                                     w(i, j, k - 1) * (w(i, j, k - 1) + 2.0 * w(i, j, k)));
                    double diffuse_x = nu / hx / hx * (w(i + 1, j, k) - 2.0 * w(i, j, k) + w(i - 1, j, k));
                    double diffuse_y = nu / hy / hy * (w(i, j + 1, k) - 2.0 * w(i, j, k) + w(i, j - 1, k));
                    double diffuse_z = nu / hz / hz * (w(i, j, k + 1) - 2.0 * w(i, j, k) + w(i, j, k - 1));

                    w_temp(i, j, k) = w(i, j, k) - dt * (conv_x + conv_y + conv_z - diffuse_x - diffuse_y - diffuse_z);
                }
            }
        }
    }
}

void ConcatNSSolver3D::euler_conv_diff_outer()
{
    for (auto& domain : domains)
    {
        field3& u = *u_field_map[domain];
        field3& v = *v_field_map[domain];
        field3& w = *w_field_map[domain];
        field3& p = *p_field_map[domain];

        field3& u_temp = *u_temp_field_map[domain];
        field3& v_temp = *v_temp_field_map[domain];
        field3& w_temp = *w_temp_field_map[domain];

        field2& u_xneg_buffer = *u_buffer_map[domain][LocationType::XNegative];
        field2& u_xpos_buffer = *u_buffer_map[domain][LocationType::XPositive];
        field2& u_yneg_buffer = *u_buffer_map[domain][LocationType::YNegative];
        field2& u_ypos_buffer = *u_buffer_map[domain][LocationType::YPositive];
        field2& u_zneg_buffer = *u_buffer_map[domain][LocationType::ZNegative];
        field2& u_zpos_buffer = *u_buffer_map[domain][LocationType::ZPositive];

        field2& v_xneg_buffer = *v_buffer_map[domain][LocationType::XNegative];
        field2& v_xpos_buffer = *v_buffer_map[domain][LocationType::XPositive];
        field2& v_yneg_buffer = *v_buffer_map[domain][LocationType::YNegative];
        field2& v_ypos_buffer = *v_buffer_map[domain][LocationType::YPositive];
        field2& v_zneg_buffer = *v_buffer_map[domain][LocationType::ZNegative];
        field2& v_zpos_buffer = *v_buffer_map[domain][LocationType::ZPositive];

        field2& w_xneg_buffer = *w_buffer_map[domain][LocationType::XNegative];
        field2& w_xpos_buffer = *w_buffer_map[domain][LocationType::XPositive];
        field2& w_yneg_buffer = *w_buffer_map[domain][LocationType::YNegative];
        field2& w_ypos_buffer = *w_buffer_map[domain][LocationType::YPositive];
        field2& w_zneg_buffer = *w_buffer_map[domain][LocationType::ZNegative];
        field2& w_zpos_buffer = *w_buffer_map[domain][LocationType::ZPositive];

        double* u_corner_along_y = u_corner_y_map[domain];
        double* u_corner_along_z = u_corner_z_map[domain];
        double* v_corner_along_x = v_corner_x_map[domain];
        double* v_corner_along_z = v_corner_z_map[domain];
        double* w_corner_along_x = w_corner_x_map[domain];
        double* w_corner_along_y = w_corner_y_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        int    nz = u.get_nz();
        double hx = domain->hx;
        double hy = domain->hy;
        double hz = domain->hz;

        double hx_xneg_adj = hx;
        double hx_xpos_adj = hx;
        double hy_yneg_adj = hy;
        double hy_ypos_adj = hy;
        double hz_zneg_adj = hz;
        double hz_zpos_adj = hz;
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
            if (const auto lit = adj_it->second.find(LocationType::ZNegative); lit != adj_it->second.end())
                hz_zneg_adj = lit->second->hz;
            if (const auto lit = adj_it->second.find(LocationType::ZPositive); lit != adj_it->second.end())
                hz_zpos_adj = lit->second->hz;
        }
        const double hx_xneg_seam = (hx_xneg_adj == hx) ? hx : (0.5 * (hx + hx_xneg_adj));
        const double hx_xpos_seam = (hx_xpos_adj == hx) ? hx : (0.5 * (hx + hx_xpos_adj));
        const double hy_yneg_seam = (hy_yneg_adj == hy) ? hy : (0.5 * (hy + hy_yneg_adj));
        const double hy_ypos_seam = (hy_ypos_adj == hy) ? hy : (0.5 * (hy + hy_ypos_adj));
        const double hz_zneg_seam = (hz_zneg_adj == hz) ? hz : (0.5 * (hz + hz_zneg_adj));
        const double hz_zpos_seam = (hz_zpos_adj == hz) ? hz : (0.5 * (hz + hz_zpos_adj));

        auto bound_cal_u = [&](int i, int j, int k) {
            double u_ijk = u(i, j, k);
            double u_im1 = i == 0 ? u_xneg_buffer(j, k) : u(i - 1, j, k);
            double u_ip1 = i == nx - 1 ? u_xpos_buffer(j, k) : u(i + 1, j, k);
            double u_jm1 = j == 0 ? u_yneg_buffer(i, k) : u(i, j - 1, k);
            double u_jp1 = j == ny - 1 ? u_ypos_buffer(i, k) : u(i, j + 1, k);
            double u_km1 = k == 0 ? u_zneg_buffer(i, j) : u(i, j, k - 1);
            double u_kp1 = k == nz - 1 ? u_zpos_buffer(i, j) : u(i, j, k + 1);

            double v_im1_jp1 = i == 0 ? (j == ny - 1 ? v_corner_along_z[k] : v_xneg_buffer(j + 1, k)) :
                                        (j == ny - 1 ? v_ypos_buffer(i - 1, k) : v(i - 1, j + 1, k));
            double v_jp1     = j == ny - 1 ? v_ypos_buffer(i, k) : v(i, j + 1, k);
            double v_im1     = i == 0 ? v_xneg_buffer(j, k) : v(i - 1, j, k);

            double w_im1_kp1 = i == 0 ? (k == nz - 1 ? w_corner_along_y[j] : w_xneg_buffer(j, k + 1)) :
                                        (k == nz - 1 ? w_zpos_buffer(i - 1, j) : w(i - 1, j, k + 1));
            double w_kp1     = k == nz - 1 ? w_zpos_buffer(i, j) : w(i, j, k + 1);
            double w_im1     = i == 0 ? w_xneg_buffer(j, k) : w(i - 1, j, k);

            const double hx_cv  = (i == 0 && hx_xneg_adj != hx) ? hx_xneg_seam : hx;
            double       conv_x = 0.25 / hx_cv * (u_ip1 * (u_ip1 + 2.0 * u_ijk) - u_im1 * (u_im1 + 2.0 * u_ijk));
            double       conv_y;
            if ((i == 0 && hx_xneg_adj != hx) || (j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double u_top = (j == ny - 1 && hy_ypos_adj != hy) ?
                                         ((hy_ypos_adj * u_ijk + hy * u_jp1) / (hy + hy_ypos_adj)) :
                                         (0.5 * (u_ijk + u_jp1));
                const double u_bot = (j == 0 && hy_yneg_adj != hy) ?
                                         ((hy * u_jm1 + hy_yneg_adj * u_ijk) / (hy + hy_yneg_adj)) :
                                         (0.5 * (u_jm1 + u_ijk));
                const double v_top = (i == 0 && hx_xneg_adj != hx) ?
                                         ((hx_xneg_adj * v_im1_jp1 + hx * v_jp1) / (hx + hx_xneg_adj)) :
                                         (0.5 * (v_im1_jp1 + v_jp1));
                const double v_bot = (i == 0 && hx_xneg_adj != hx) ?
                                         ((hx_xneg_adj * v_im1 + hx * v(i, j, k)) / (hx + hx_xneg_adj)) :
                                         (0.5 * (v_im1 + v(i, j, k)));
                conv_y             = (u_top * v_top - u_bot * v_bot) / hy;
            }
            else
            {
                conv_y = 0.25 / hy * ((u_ijk + u_jp1) * (v_im1_jp1 + v_jp1) - (u_jm1 + u_ijk) * (v_im1 + v(i, j, k)));
            }
            double conv_z;
            if ((i == 0 && hx_xneg_adj != hx) || (k == 0 && hz_zneg_adj != hz) || (k == nz - 1 && hz_zpos_adj != hz))
            {
                const double u_front = (k == nz - 1 && hz_zpos_adj != hz) ?
                                           ((hz_zpos_adj * u_ijk + hz * u_kp1) / (hz + hz_zpos_adj)) :
                                           (0.5 * (u_ijk + u_kp1));
                const double u_back  = (k == 0 && hz_zneg_adj != hz) ?
                                           ((hz * u_km1 + hz_zneg_adj * u_ijk) / (hz + hz_zneg_adj)) :
                                           (0.5 * (u_km1 + u_ijk));
                const double w_front = (i == 0 && hx_xneg_adj != hx) ?
                                           ((hx_xneg_adj * w_im1_kp1 + hx * w_kp1) / (hx + hx_xneg_adj)) :
                                           (0.5 * (w_im1_kp1 + w_kp1));
                const double w_back  = (i == 0 && hx_xneg_adj != hx) ?
                                           ((hx_xneg_adj * w_im1 + hx * w(i, j, k)) / (hx + hx_xneg_adj)) :
                                           (0.5 * (w_im1 + w(i, j, k)));
                conv_z               = (u_front * w_front - u_back * w_back) / hz;
            }
            else
            {
                conv_z = 0.25 / hz * ((u_ijk + u_kp1) * (w_im1_kp1 + w_kp1) - (u_km1 + u_ijk) * (w_im1 + w(i, j, k)));
            }
            double diffuse_x = (i == 0 && hx_xneg_adj != hx) ?
                                   (nu * ((u_ip1 - u_ijk) / hx - (u_ijk - u_im1) / hx_xneg_adj) / hx_xneg_seam) :
                                   (nu / hx / hx * (u_ip1 - 2.0 * u_ijk + u_im1));
            double diffuse_y;
            if ((j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double dy_top = (j == ny - 1) ? hy_ypos_seam : hy;
                const double dy_bot = (j == 0) ? hy_yneg_seam : hy;
                diffuse_y           = nu * ((u_jp1 - u_ijk) / dy_top - (u_ijk - u_jm1) / dy_bot) / hy;
            }
            else
            {
                diffuse_y = nu / hy / hy * (u_jp1 - 2.0 * u_ijk + u_jm1);
            }
            double diffuse_z;
            if ((k == 0 && hz_zneg_adj != hz) || (k == nz - 1 && hz_zpos_adj != hz))
            {
                const double dz_front = (k == nz - 1) ? hz_zpos_seam : hz;
                const double dz_back  = (k == 0) ? hz_zneg_seam : hz;
                diffuse_z             = nu * ((u_kp1 - u_ijk) / dz_front - (u_ijk - u_km1) / dz_back) / hz;
            }
            else
            {
                diffuse_z = nu / hz / hz * (u_kp1 - 2.0 * u_ijk + u_km1);
            }

            u_temp(i, j, k) = u_ijk - dt * (conv_x + conv_y + conv_z - diffuse_x - diffuse_y - diffuse_z);
        };

        auto bound_cal_v = [&](int i, int j, int k) {
            double v_ijk = v(i, j, k);
            double v_im1 = i == 0 ? v_xneg_buffer(j, k) : v(i - 1, j, k);
            double v_ip1 = i == nx - 1 ? v_xpos_buffer(j, k) : v(i + 1, j, k);
            double v_jm1 = j == 0 ? v_yneg_buffer(i, k) : v(i, j - 1, k);
            double v_jp1 = j == ny - 1 ? v_ypos_buffer(i, k) : v(i, j + 1, k);
            double v_km1 = k == 0 ? v_zneg_buffer(i, j) : v(i, j, k - 1);
            double v_kp1 = k == nz - 1 ? v_zpos_buffer(i, j) : v(i, j, k + 1);

            double u_ip1_jm1 = i == nx - 1 ? (j == 0 ? u_corner_along_z[k] : u_xpos_buffer(j - 1, k)) :
                                             (j == 0 ? u_yneg_buffer(i + 1, k) : u(i + 1, j - 1, k));
            double u_ip1     = i == nx - 1 ? u_xpos_buffer(j, k) : u(i + 1, j, k);
            double u_jm1     = j == 0 ? u_yneg_buffer(i, k) : u(i, j - 1, k);

            double w_jm1_kp1 = j == 0 ? (k == nz - 1 ? w_corner_along_x[i] : w_yneg_buffer(i, k + 1)) :
                                        (k == nz - 1 ? w_zpos_buffer(i, j - 1) : w(i, j - 1, k + 1));
            double w_kp1     = k == nz - 1 ? w_zpos_buffer(i, j) : w(i, j, k + 1);
            double w_jm1     = j == 0 ? w_yneg_buffer(i, k) : w(i, j - 1, k);

            const double hy_cv = (j == 0 && hy_yneg_adj != hy) ? hy_yneg_seam : hy;
            double       conv_x;
            if ((j == 0 && hy_yneg_adj != hy) || (i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double v_right = (i == nx - 1 && hx_xpos_adj != hx) ?
                                           ((hx_xpos_adj * v_ijk + hx * v_ip1) / (hx + hx_xpos_adj)) :
                                           (0.5 * (v_ijk + v_ip1));
                const double v_left  = (i == 0 && hx_xneg_adj != hx) ?
                                           ((hx * v_im1 + hx_xneg_adj * v_ijk) / (hx + hx_xneg_adj)) :
                                           (0.5 * (v_im1 + v_ijk));
                const double u_right = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * u_ip1_jm1 + hy * u_ip1) / (hy + hy_yneg_adj)) :
                                           (0.5 * (u_ip1_jm1 + u_ip1));
                const double u_left  = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * u_jm1 + hy * u(i, j, k)) / (hy + hy_yneg_adj)) :
                                           (0.5 * (u_jm1 + u(i, j, k)));
                conv_x               = (v_right * u_right - v_left * u_left) / hx;
            }
            else
            {
                conv_x = 0.25 / hx * ((v_ijk + v_ip1) * (u_ip1_jm1 + u_ip1) - (v_im1 + v_ijk) * (u_jm1 + u(i, j, k)));
            }
            double conv_y = 0.25 / hy_cv * (v_jp1 * (v_jp1 + 2.0 * v_ijk) - v_jm1 * (v_jm1 + 2.0 * v_ijk));
            double conv_z;
            if ((j == 0 && hy_yneg_adj != hy) || (k == 0 && hz_zneg_adj != hz) || (k == nz - 1 && hz_zpos_adj != hz))
            {
                const double v_front = (k == nz - 1 && hz_zpos_adj != hz) ?
                                           ((hz_zpos_adj * v_ijk + hz * v_kp1) / (hz + hz_zpos_adj)) :
                                           (0.5 * (v_ijk + v_kp1));
                const double v_back  = (k == 0 && hz_zneg_adj != hz) ?
                                           ((hz * v_km1 + hz_zneg_adj * v_ijk) / (hz + hz_zneg_adj)) :
                                           (0.5 * (v_km1 + v_ijk));
                const double w_front = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * w_jm1_kp1 + hy * w_kp1) / (hy + hy_yneg_adj)) :
                                           (0.5 * (w_jm1_kp1 + w_kp1));
                const double w_back  = (j == 0 && hy_yneg_adj != hy) ?
                                           ((hy_yneg_adj * w_jm1 + hy * w(i, j, k)) / (hy + hy_yneg_adj)) :
                                           (0.5 * (w_jm1 + w(i, j, k)));
                conv_z               = (v_front * w_front - v_back * w_back) / hz;
            }
            else
            {
                conv_z = 0.25 / hz * ((v_ijk + v_kp1) * (w_jm1_kp1 + w_kp1) - (v_km1 + v_ijk) * (w_jm1 + w(i, j, k)));
            }
            double diffuse_x;
            if ((i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double dx_right = (i == nx - 1) ? hx_xpos_seam : hx;
                const double dx_left  = (i == 0) ? hx_xneg_seam : hx;
                diffuse_x             = nu * ((v_ip1 - v_ijk) / dx_right - (v_ijk - v_im1) / dx_left) / hx;
            }
            else
            {
                diffuse_x = nu / hx / hx * (v_ip1 - 2.0 * v_ijk + v_im1);
            }
            double diffuse_y = (j == 0 && hy_yneg_adj != hy) ?
                                   (nu * ((v_jp1 - v_ijk) / hy - (v_ijk - v_jm1) / hy_yneg_adj) / hy_yneg_seam) :
                                   (nu / hy / hy * (v_jp1 - 2.0 * v_ijk + v_jm1));
            double diffuse_z;
            if ((k == 0 && hz_zneg_adj != hz) || (k == nz - 1 && hz_zpos_adj != hz))
            {
                const double dz_front = (k == nz - 1) ? hz_zpos_seam : hz;
                const double dz_back  = (k == 0) ? hz_zneg_seam : hz;
                diffuse_z             = nu * ((v_kp1 - v_ijk) / dz_front - (v_ijk - v_km1) / dz_back) / hz;
            }
            else
            {
                diffuse_z = nu / hz / hz * (v_kp1 - 2.0 * v_ijk + v_km1);
            }

            v_temp(i, j, k) = v_ijk - dt * (conv_x + conv_y + conv_z - diffuse_x - diffuse_y - diffuse_z);
        };

        auto bound_cal_w = [&](int i, int j, int k) {
            double w_ijk = w(i, j, k);
            double w_im1 = i == 0 ? w_xneg_buffer(j, k) : w(i - 1, j, k);
            double w_ip1 = i == nx - 1 ? w_xpos_buffer(j, k) : w(i + 1, j, k);
            double w_jm1 = j == 0 ? w_yneg_buffer(i, k) : w(i, j - 1, k);
            double w_jp1 = j == ny - 1 ? w_ypos_buffer(i, k) : w(i, j + 1, k);
            double w_km1 = k == 0 ? w_zneg_buffer(i, j) : w(i, j, k - 1);
            double w_kp1 = k == nz - 1 ? w_zpos_buffer(i, j) : w(i, j, k + 1);

            double u_ip1_km1 = i == nx - 1 ? (k == 0 ? u_corner_along_y[j] : u_xpos_buffer(j, k - 1)) :
                                             (k == 0 ? u_zneg_buffer(i + 1, j) : u(i + 1, j, k - 1));
            double u_ip1     = i == nx - 1 ? u_xpos_buffer(j, k) : u(i + 1, j, k);
            double u_km1     = k == 0 ? u_zneg_buffer(i, j) : u(i, j, k - 1);

            double v_jp1_km1 = j == ny - 1 ? (k == 0 ? v_corner_along_x[i] : v_ypos_buffer(i, k - 1)) :
                                             (k == 0 ? v_zneg_buffer(i, j + 1) : v(i, j + 1, k - 1));
            double v_jp1     = j == ny - 1 ? v_ypos_buffer(i, k) : v(i, j + 1, k);
            double v_km1     = k == 0 ? v_zneg_buffer(i, j) : v(i, j, k - 1);

            const double hz_cv = (k == 0 && hz_zneg_adj != hz) ? hz_zneg_seam : hz;
            double       conv_x;
            if ((k == 0 && hz_zneg_adj != hz) || (i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double w_right = (i == nx - 1 && hx_xpos_adj != hx) ?
                                           ((hx_xpos_adj * w_ijk + hx * w_ip1) / (hx + hx_xpos_adj)) :
                                           (0.5 * (w_ijk + w_ip1));
                const double w_left  = (i == 0 && hx_xneg_adj != hx) ?
                                           ((hx * w_im1 + hx_xneg_adj * w_ijk) / (hx + hx_xneg_adj)) :
                                           (0.5 * (w_im1 + w_ijk));
                const double u_right = (k == 0 && hz_zneg_adj != hz) ?
                                           ((hz_zneg_adj * u_ip1_km1 + hz * u_ip1) / (hz + hz_zneg_adj)) :
                                           (0.5 * (u_ip1_km1 + u_ip1));
                const double u_left  = (k == 0 && hz_zneg_adj != hz) ?
                                           ((hz_zneg_adj * u_km1 + hz * u(i, j, k)) / (hz + hz_zneg_adj)) :
                                           (0.5 * (u_km1 + u(i, j, k)));
                conv_x               = (w_right * u_right - w_left * u_left) / hx;
            }
            else
            {
                conv_x = 0.25 / hx * ((w_ijk + w_ip1) * (u_ip1_km1 + u_ip1) - (w_im1 + w_ijk) * (u_km1 + u(i, j, k)));
            }
            double conv_y;
            if ((k == 0 && hz_zneg_adj != hz) || (j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double w_top = (j == ny - 1 && hy_ypos_adj != hy) ?
                                         ((hy_ypos_adj * w_ijk + hy * w_jp1) / (hy + hy_ypos_adj)) :
                                         (0.5 * (w_ijk + w_jp1));
                const double w_bot = (j == 0 && hy_yneg_adj != hy) ?
                                         ((hy * w_jm1 + hy_yneg_adj * w_ijk) / (hy + hy_yneg_adj)) :
                                         (0.5 * (w_jm1 + w_ijk));
                const double v_top = (k == 0 && hz_zneg_adj != hz) ?
                                         ((hz_zneg_adj * v_jp1_km1 + hz * v_jp1) / (hz + hz_zneg_adj)) :
                                         (0.5 * (v_jp1_km1 + v_jp1));
                const double v_bot = (k == 0 && hz_zneg_adj != hz) ?
                                         ((hz_zneg_adj * v_km1 + hz * v(i, j, k)) / (hz + hz_zneg_adj)) :
                                         (0.5 * (v_km1 + v(i, j, k)));
                conv_y             = (w_top * v_top - w_bot * v_bot) / hy;
            }
            else
            {
                conv_y = 0.25 / hy * ((w_ijk + w_jp1) * (v_jp1_km1 + v_jp1) - (w_jm1 + w_ijk) * (v_km1 + v(i, j, k)));
            }
            double conv_z = 0.25 / hz_cv * (w_kp1 * (w_kp1 + 2.0 * w_ijk) - w_km1 * (w_km1 + 2.0 * w_ijk));

            double diffuse_x;
            if ((i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
            {
                const double dx_right = (i == nx - 1) ? hx_xpos_seam : hx;
                const double dx_left  = (i == 0) ? hx_xneg_seam : hx;
                diffuse_x             = nu * ((w_ip1 - w_ijk) / dx_right - (w_ijk - w_im1) / dx_left) / hx;
            }
            else
            {
                diffuse_x = nu / hx / hx * (w_ip1 - 2.0 * w_ijk + w_im1);
            }
            double diffuse_y;
            if ((j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
            {
                const double dy_top = (j == ny - 1) ? hy_ypos_seam : hy;
                const double dy_bot = (j == 0) ? hy_yneg_seam : hy;
                diffuse_y           = nu * ((w_jp1 - w_ijk) / dy_top - (w_ijk - w_jm1) / dy_bot) / hy;
            }
            else
            {
                diffuse_y = nu / hy / hy * (w_jp1 - 2.0 * w_ijk + w_jm1);
            }
            double diffuse_z = (k == 0 && hz_zneg_adj != hz) ?
                                   (nu * ((w_kp1 - w_ijk) / hz - (w_ijk - w_km1) / hz_zneg_adj) / hz_zneg_seam) :
                                   (nu / hz / hz * (w_kp1 - 2.0 * w_ijk + w_km1));

            w_temp(i, j, k) = w_ijk - dt * (conv_x + conv_y + conv_z - diffuse_x - diffuse_y - diffuse_z);
        };

        OPENMP_PARALLEL_FOR()
        for (int j = 0; j < ny; j++)
        {
            for (int k = 0; k < nz; k++)
            {
                if (u_var->boundary_type_map[domain][LocationType::XNegative] == PDEBoundaryType::Adjacented)
                    bound_cal_u(0, j, k);
                bound_cal_u(nx - 1, j, k);
                bound_cal_v(0, j, k);
                bound_cal_v(nx - 1, j, k);
                bound_cal_w(0, j, k);
                bound_cal_w(nx - 1, j, k);
            }
        }

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int k = 0; k < nz; k++)
            {
                bound_cal_u(i, 0, k);
                bound_cal_u(i, ny - 1, k);
                if (v_var->boundary_type_map[domain][LocationType::YNegative] == PDEBoundaryType::Adjacented)
                    bound_cal_v(i, 0, k);
                bound_cal_v(i, ny - 1, k);
                bound_cal_w(i, 0, k);
                bound_cal_w(i, ny - 1, k);
            }
        }

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                bound_cal_u(i, j, 0);
                bound_cal_u(i, j, nz - 1);
                bound_cal_v(i, j, 0);
                bound_cal_v(i, j, nz - 1);
                if (w_var->boundary_type_map[domain][LocationType::ZNegative] == PDEBoundaryType::Adjacented)
                    bound_cal_w(i, j, 0);
                bound_cal_w(i, j, nz - 1);
            }
        }

        swap_field_data(u, u_temp);
        swap_field_data(v, v_temp);
        swap_field_data(w, w_temp);
    }
}