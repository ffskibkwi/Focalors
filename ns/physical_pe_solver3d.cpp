#include "physical_pe_solver3d.h"

#include <algorithm>
#include <cmath>

namespace
{
    inline double centered_derivative_3pt(double val_neg, double val_ctr, double val_pos, double h_neg, double h_pos)
    {
        if (std::abs(h_neg - h_pos) <= 1.0e-14 * std::max(h_neg, h_pos))
            return (val_pos - val_neg) / (2.0 * h_neg);

        const double h_neg_sq = h_neg * h_neg;
        const double h_pos_sq = h_pos * h_pos;
        return (h_neg_sq * val_pos + (h_pos_sq - h_neg_sq) * val_ctr - h_pos_sq * val_neg) /
               (h_neg * h_pos * (h_neg + h_pos));
    }
} // namespace

PhysicalPESolver3D::PhysicalPESolver3D(Variable3D*            in_u_var,
                                       Variable3D*            in_v_var,
                                       Variable3D*            in_w_var,
                                       Variable3D*            in_p_var,
                                       ConcatPoissonSolver3D* in_p_solver,
                                       double                 in_rho)
    : u_var(in_u_var)
    , v_var(in_v_var)
    , w_var(in_w_var)
    , p_var(in_p_var)
    , p_solver(in_p_solver)
    , rho(in_rho)
{
    auto& domains = u_var->geometry->domains;
    for (auto& domain : domains)
    {
        auto u_field = u_var->field_map[domain];
        auto v_field = v_var->field_map[domain];
        auto w_field = w_var->field_map[domain];

        u_xpos_ypos_corner_map[domain] = new double[static_cast<std::size_t>(u_field->get_nz())]();
        u_xpos_zpos_corner_map[domain] = new double[static_cast<std::size_t>(u_field->get_ny())]();
        v_xpos_ypos_corner_map[domain] = new double[static_cast<std::size_t>(v_field->get_nz())]();
        v_ypos_zpos_corner_map[domain] = new double[static_cast<std::size_t>(v_field->get_nx())]();
        w_xpos_zpos_corner_map[domain] = new double[static_cast<std::size_t>(w_field->get_ny())]();
        w_ypos_zpos_corner_map[domain] = new double[static_cast<std::size_t>(w_field->get_nx())]();

        // debug

        dudx_map[domain] = new field3(u_field->get_nx(), u_field->get_ny(), u_field->get_nz(), "C_u_" + domain->name);
        dudy_map[domain] = new field3(v_field->get_nx(), v_field->get_ny(), v_field->get_nz(), "C_v_" + domain->name);
        dudz_map[domain] = new field3(w_field->get_nx(), w_field->get_ny(), w_field->get_nz(), "C_w_" + domain->name);

        dvdx_map[domain] = new field3(u_field->get_nx(), u_field->get_ny(), u_field->get_nz(), "C_u_" + domain->name);
        dvdy_map[domain] = new field3(v_field->get_nx(), v_field->get_ny(), v_field->get_nz(), "C_v_" + domain->name);
        dvdz_map[domain] = new field3(w_field->get_nx(), w_field->get_ny(), w_field->get_nz(), "C_w_" + domain->name);

        dwdx_map[domain] = new field3(u_field->get_nx(), u_field->get_ny(), u_field->get_nz(), "C_u_" + domain->name);
        dwdy_map[domain] = new field3(v_field->get_nx(), v_field->get_ny(), v_field->get_nz(), "C_v_" + domain->name);
        dwdz_map[domain] = new field3(w_field->get_nx(), w_field->get_ny(), w_field->get_nz(), "C_w_" + domain->name);
    }
}

PhysicalPESolver3D::~PhysicalPESolver3D()
{
    for (auto& [domain, buffer] : u_xpos_ypos_corner_map)
        delete[] buffer;
    for (auto& [domain, buffer] : u_xpos_zpos_corner_map)
        delete[] buffer;
    for (auto& [domain, buffer] : v_xpos_ypos_corner_map)
        delete[] buffer;
    for (auto& [domain, buffer] : v_ypos_zpos_corner_map)
        delete[] buffer;
    for (auto& [domain, buffer] : w_xpos_zpos_corner_map)
        delete[] buffer;
    for (auto& [domain, buffer] : w_ypos_zpos_corner_map)
        delete[] buffer;

    // debug
    for (auto& [domain, field] : dudx_map)
        delete field;
    for (auto& [domain, field] : dudy_map)
        delete field;
    for (auto& [domain, field] : dudz_map)
        delete field;

    for (auto& [domain, field] : dvdx_map)
        delete field;
    for (auto& [domain, field] : dvdy_map)
        delete field;
    for (auto& [domain, field] : dvdz_map)
        delete field;

    for (auto& [domain, field] : dwdx_map)
        delete field;
    for (auto& [domain, field] : dwdy_map)
        delete field;
    for (auto& [domain, field] : dwdz_map)
        delete field;
}

void PhysicalPESolver3D::solve()
{
    phys_boundary_update();
    nondiag_shared_boundary_update();
    diag_shared_boundary_update();
    calc_rhs();
    p_solver->solve();
}

void PhysicalPESolver3D::calc_rhs()
{
    auto& domains = u_var->geometry->domains;
    for (auto& domain : domains)
    {
        // redirect in convenience of using ns code
        field3& u = *u_var->field_map[domain];
        field3& v = *v_var->field_map[domain];
        field3& w = *w_var->field_map[domain];
        field3& p = *p_var->field_map[domain];

        field2& u_xneg_buffer = *u_var->buffer_map[domain][LocationType::XNegative];
        field2& u_xpos_buffer = *u_var->buffer_map[domain][LocationType::XPositive];
        field2& u_yneg_buffer = *u_var->buffer_map[domain][LocationType::YNegative];
        field2& u_ypos_buffer = *u_var->buffer_map[domain][LocationType::YPositive];
        field2& u_zneg_buffer = *u_var->buffer_map[domain][LocationType::ZNegative];
        field2& u_zpos_buffer = *u_var->buffer_map[domain][LocationType::ZPositive];

        field2& v_xneg_buffer = *v_var->buffer_map[domain][LocationType::XNegative];
        field2& v_xpos_buffer = *v_var->buffer_map[domain][LocationType::XPositive];
        field2& v_yneg_buffer = *v_var->buffer_map[domain][LocationType::YNegative];
        field2& v_ypos_buffer = *v_var->buffer_map[domain][LocationType::YPositive];
        field2& v_zneg_buffer = *v_var->buffer_map[domain][LocationType::ZNegative];
        field2& v_zpos_buffer = *v_var->buffer_map[domain][LocationType::ZPositive];

        field2& w_xneg_buffer = *w_var->buffer_map[domain][LocationType::XNegative];
        field2& w_xpos_buffer = *w_var->buffer_map[domain][LocationType::XPositive];
        field2& w_yneg_buffer = *w_var->buffer_map[domain][LocationType::YNegative];
        field2& w_ypos_buffer = *w_var->buffer_map[domain][LocationType::YPositive];
        field2& w_zneg_buffer = *w_var->buffer_map[domain][LocationType::ZNegative];
        field2& w_zpos_buffer = *w_var->buffer_map[domain][LocationType::ZPositive];

        double* u_corner_along_y = u_var->corner_y_map[domain];
        double* u_corner_along_z = u_var->corner_z_map[domain];
        double* v_corner_along_x = v_var->corner_x_map[domain];
        double* v_corner_along_z = v_var->corner_z_map[domain];
        double* w_corner_along_x = w_var->corner_x_map[domain];
        double* w_corner_along_y = w_var->corner_y_map[domain];

        double* u_xpos_ypos_corner = u_xpos_ypos_corner_map[domain];
        double* u_xpos_zpos_corner = u_xpos_zpos_corner_map[domain];
        double* v_xpos_ypos_corner = v_xpos_ypos_corner_map[domain];
        double* v_ypos_zpos_corner = v_ypos_zpos_corner_map[domain];
        double* w_xpos_zpos_corner = w_xpos_zpos_corner_map[domain];
        double* w_ypos_zpos_corner = w_ypos_zpos_corner_map[domain];

        // debug
        field3& dudx = *dudx_map[domain];
        field3& dudy = *dudy_map[domain];
        field3& dudz = *dudz_map[domain];

        field3& dvdx = *dvdx_map[domain];
        field3& dvdy = *dvdy_map[domain];
        field3& dvdz = *dvdz_map[domain];

        field3& dwdx = *dwdx_map[domain];
        field3& dwdy = *dwdy_map[domain];
        field3& dwdz = *dwdz_map[domain];

        int    nx = u.get_nx();
        int    ny = u.get_ny();
        int    nz = u.get_nz();
        double hx = domain->hx;
        double hy = domain->hy;
        double hz = domain->hz;

        double hx_xneg_seam = hx;
        double hx_xpos_seam = hx;
        double hy_yneg_seam = hy;
        double hy_ypos_seam = hy;
        double hz_zneg_seam = hz;
        double hz_zpos_seam = hz;
        const auto& adjacency = u_var->geometry->adjacency;
        if (const auto adj_it = adjacency.find(domain); adj_it != adjacency.end())
        {
            if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
            {
                const double adj_hx = lit->second->hx;
                hx_xneg_seam        = (adj_hx == hx) ? hx : (0.5 * (hx + adj_hx));
            }
            if (const auto lit = adj_it->second.find(LocationType::XPositive); lit != adj_it->second.end())
            {
                const double adj_hx = lit->second->hx;
                hx_xpos_seam        = (adj_hx == hx) ? hx : (0.5 * (hx + adj_hx));
            }
            if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
            {
                const double adj_hy = lit->second->hy;
                hy_yneg_seam        = (adj_hy == hy) ? hy : (0.5 * (hy + adj_hy));
            }
            if (const auto lit = adj_it->second.find(LocationType::YPositive); lit != adj_it->second.end())
            {
                const double adj_hy = lit->second->hy;
                hy_ypos_seam        = (adj_hy == hy) ? hy : (0.5 * (hy + adj_hy));
            }
            if (const auto lit = adj_it->second.find(LocationType::ZNegative); lit != adj_it->second.end())
            {
                const double adj_hz = lit->second->hz;
                hz_zneg_seam        = (adj_hz == hz) ? hz : (0.5 * (hz + adj_hz));
            }
            if (const auto lit = adj_it->second.find(LocationType::ZPositive); lit != adj_it->second.end())
            {
                const double adj_hz = lit->second->hz;
                hz_zpos_seam        = (adj_hz == hz) ? hz : (0.5 * (hz + adj_hz));
            }
        }

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            const double h_neg_x = (i == 0) ? hx_xneg_seam : hx;
            const double h_pos_x = (i == nx - 1) ? hx_xpos_seam : hx;
            for (int j = 0; j < ny; j++)
            {
                const double h_neg_y = (j == 0) ? hy_yneg_seam : hy;
                const double h_pos_y = (j == ny - 1) ? hy_ypos_seam : hy;
                for (int k = 0; k < nz; k++)
                {
                    const double h_neg_z = (k == 0) ? hz_zneg_seam : hz;
                    const double h_pos_z = (k == nz - 1) ? hz_zpos_seam : hz;

                    std::array<std::array<double, 3>, 3> L;

                    double u_ijk = u(i, j, k);
                    double u_im1 = i == 0 ? u_xneg_buffer(j, k) : u(i - 1, j, k);
                    double u_ip1 = i == nx - 1 ? u_xpos_buffer(j, k) : u(i + 1, j, k);
                    double u_jm1 = j == 0 ? u_yneg_buffer(i, k) : u(i, j - 1, k);
                    double u_jp1 = j == ny - 1 ? u_ypos_buffer(i, k) : u(i, j + 1, k);
                    double u_km1 = k == 0 ? u_zneg_buffer(i, j) : u(i, j, k - 1);
                    double u_kp1 = k == nz - 1 ? u_zpos_buffer(i, j) : u(i, j, k + 1);

                    double u_ip1_jm1 = i == nx - 1 ? (j == 0 ? u_corner_along_z[k] : u_xpos_buffer(j - 1, k)) :
                                                     (j == 0 ? u_yneg_buffer(i + 1, k) : u(i + 1, j - 1, k));
                    double u_ip1_jp1 = i == nx - 1 ? (j == ny - 1 ? u_xpos_ypos_corner[k] : u_xpos_buffer(j + 1, k)) :
                                                     (j == ny - 1 ? u_ypos_buffer(i + 1, k) : u(i + 1, j + 1, k));
                    double u_ip1_km1 = i == nx - 1 ? (k == 0 ? u_corner_along_y[j] : u_xpos_buffer(j, k - 1)) :
                                                     (k == 0 ? u_zneg_buffer(i + 1, j) : u(i + 1, j, k - 1));
                    double u_ip1_kp1 = i == nx - 1 ? (k == nz - 1 ? u_xpos_zpos_corner[j] : u_xpos_buffer(j, k + 1)) :
                                                     (k == nz - 1 ? u_zpos_buffer(i + 1, j) : u(i + 1, j, k + 1));

                    // dudy $(u_{i, j+1, k} + u_{i+1, j+1, k}) - (u_{i, j-1, k} + u_{i+1, j-1, k})$
                    // dudz $(u_{i, j, k+1} + u_{i+1, j, k+1}) - (u_{i, j, k-1} + u_{i+1, j, k-1})$

                    L[0][0] = (u_ip1 - u_ijk) / hx;
                    if (h_neg_y == hy && h_pos_y == hy)
                    {
                        L[0][1] = (u_jp1 + u_ip1_jp1 - u_jm1 - u_ip1_jm1) / 4.0 / hy;
                    }
                    else
                    {
                        L[0][1] = centered_derivative_3pt(0.5 * (u_jm1 + u_ip1_jm1),
                                                          0.5 * (u_ijk + u_ip1),
                                                          0.5 * (u_jp1 + u_ip1_jp1),
                                                          h_neg_y,
                                                          h_pos_y);
                    }
                    if (h_neg_z == hz && h_pos_z == hz)
                    {
                        L[0][2] = (u_kp1 + u_ip1_kp1 - u_km1 - u_ip1_km1) / 4.0 / hz;
                    }
                    else
                    {
                        L[0][2] = centered_derivative_3pt(0.5 * (u_km1 + u_ip1_km1),
                                                          0.5 * (u_ijk + u_ip1),
                                                          0.5 * (u_kp1 + u_ip1_kp1),
                                                          h_neg_z,
                                                          h_pos_z);
                    }

                    // debug
                    dudx(i, j, k) = L[0][0];
                    dudy(i, j, k) = L[0][1];
                    dudz(i, j, k) = L[0][2];

                    double v_ijk = v(i, j, k);
                    double v_im1 = i == 0 ? v_xneg_buffer(j, k) : v(i - 1, j, k);
                    double v_ip1 = i == nx - 1 ? v_xpos_buffer(j, k) : v(i + 1, j, k);
                    double v_jm1 = j == 0 ? v_yneg_buffer(i, k) : v(i, j - 1, k);
                    double v_jp1 = j == ny - 1 ? v_ypos_buffer(i, k) : v(i, j + 1, k);
                    double v_km1 = k == 0 ? v_zneg_buffer(i, j) : v(i, j, k - 1);
                    double v_kp1 = k == nz - 1 ? v_zpos_buffer(i, j) : v(i, j, k + 1);

                    double v_im1_jp1 = i == 0 ? (j == ny - 1 ? v_corner_along_z[k] : v_xneg_buffer(j + 1, k)) :
                                                (j == ny - 1 ? v_ypos_buffer(i - 1, k) : v(i - 1, j + 1, k));
                    double v_ip1_jp1 = i == nx - 1 ? (j == ny - 1 ? v_xpos_ypos_corner[k] : v_xpos_buffer(j + 1, k)) :
                                                     (j == ny - 1 ? v_ypos_buffer(i + 1, k) : v(i + 1, j + 1, k));
                    double v_jp1_km1 = j == ny - 1 ? (k == 0 ? v_corner_along_x[i] : v_ypos_buffer(i, k - 1)) :
                                                     (k == 0 ? v_zneg_buffer(i, j + 1) : v(i, j + 1, k - 1));
                    double v_jp1_kp1 = j == ny - 1 ? (k == nz - 1 ? v_ypos_zpos_corner[i] : v_ypos_buffer(i, k + 1)) :
                                                     (k == nz - 1 ? v_zpos_buffer(i, j + 1) : v(i, j + 1, k + 1));

                    // dvdx $(v_{i+1, j, k} + v_{i+1, j+1, k}) - (v_{i-1, j, k} + v_{i-1, j+1, k})$
                    // dvdz $(v_{i, j, k+1} + v_{i, j+1, k+1}) - (v_{i, j, k-1} + v_{i, j+1, k-1})$

                    if (h_neg_x == hx && h_pos_x == hx)
                    {
                        L[1][0] = (v_ip1 + v_ip1_jp1 - v_im1 - v_im1_jp1) / 4.0 / hx;
                    }
                    else
                    {
                        L[1][0] = centered_derivative_3pt(0.5 * (v_im1 + v_im1_jp1),
                                                          0.5 * (v_ijk + v_jp1),
                                                          0.5 * (v_ip1 + v_ip1_jp1),
                                                          h_neg_x,
                                                          h_pos_x);
                    }
                    L[1][1] = (v_jp1 - v_ijk) / hy;
                    if (h_neg_z == hz && h_pos_z == hz)
                    {
                        L[1][2] = (v_kp1 + v_jp1_kp1 - v_km1 - v_jp1_km1) / 4.0 / hz;
                    }
                    else
                    {
                        L[1][2] = centered_derivative_3pt(0.5 * (v_km1 + v_jp1_km1),
                                                          0.5 * (v_ijk + v_jp1),
                                                          0.5 * (v_kp1 + v_jp1_kp1),
                                                          h_neg_z,
                                                          h_pos_z);
                    }

                    // debug
                    dvdx(i, j, k) = L[1][0];
                    dvdy(i, j, k) = L[1][1];
                    dvdz(i, j, k) = L[1][2];

                    double w_ijk = w(i, j, k);
                    double w_im1 = i == 0 ? w_xneg_buffer(j, k) : w(i - 1, j, k);
                    double w_ip1 = i == nx - 1 ? w_xpos_buffer(j, k) : w(i + 1, j, k);
                    double w_jm1 = j == 0 ? w_yneg_buffer(i, k) : w(i, j - 1, k);
                    double w_jp1 = j == ny - 1 ? w_ypos_buffer(i, k) : w(i, j + 1, k);
                    double w_km1 = k == 0 ? w_zneg_buffer(i, j) : w(i, j, k - 1);
                    double w_kp1 = k == nz - 1 ? w_zpos_buffer(i, j) : w(i, j, k + 1);

                    double w_im1_kp1 = i == 0 ? (k == nz - 1 ? w_corner_along_y[j] : w_xneg_buffer(j, k + 1)) :
                                                (k == nz - 1 ? w_zpos_buffer(i - 1, j) : w(i - 1, j, k + 1));
                    double w_ip1_kp1 = i == nx - 1 ? (k == nz - 1 ? w_xpos_zpos_corner[j] : w_xpos_buffer(j, k + 1)) :
                                                     (k == nz - 1 ? w_zpos_buffer(i + 1, j) : w(i + 1, j, k + 1));
                    double w_jm1_kp1 = j == 0 ? (k == nz - 1 ? w_corner_along_x[i] : w_yneg_buffer(i, k + 1)) :
                                                (k == nz - 1 ? w_zpos_buffer(i, j - 1) : w(i, j - 1, k + 1));
                    double w_jp1_kp1 = j == ny - 1 ? (k == nz - 1 ? w_ypos_zpos_corner[i] : w_ypos_buffer(i, k + 1)) :
                                                     (k == nz - 1 ? w_zpos_buffer(i, j + 1) : w(i, j + 1, k + 1));

                    // dzdx $(w_{i+1, j, k} + w_{i+1, j, k+1}) - (w_{i-1, j, k} + w_{i-1, j, k+1})$
                    // dzdy $(w_{i, j+1, k} + w_{i, j+1, k+1}) - (w_{i, j-1, k} + w_{i, j-1, k+1})$

                    if (h_neg_x == hx && h_pos_x == hx)
                    {
                        L[2][0] = (w_ip1 + w_ip1_kp1 - w_im1 - w_im1_kp1) / 4.0 / hx;
                    }
                    else
                    {
                        L[2][0] = centered_derivative_3pt(0.5 * (w_im1 + w_im1_kp1),
                                                          0.5 * (w_ijk + w_kp1),
                                                          0.5 * (w_ip1 + w_ip1_kp1),
                                                          h_neg_x,
                                                          h_pos_x);
                    }
                    if (h_neg_y == hy && h_pos_y == hy)
                    {
                        L[2][1] = (w_jp1 + w_jp1_kp1 - w_jm1 - w_jm1_kp1) / 4.0 / hy;
                    }
                    else
                    {
                        L[2][1] = centered_derivative_3pt(0.5 * (w_jm1 + w_jm1_kp1),
                                                          0.5 * (w_ijk + w_kp1),
                                                          0.5 * (w_jp1 + w_jp1_kp1),
                                                          h_neg_y,
                                                          h_pos_y);
                    }
                    L[2][2] = (w_kp1 - w_ijk) / hz;

                    // debug
                    dwdx(i, j, k) = L[2][0];
                    dwdy(i, j, k) = L[2][1];
                    dwdz(i, j, k) = L[2][2];

                    p(i, j, k) = 0.0;
                    for (int m = 0; m < 3; m++)
                        for (int n = 0; n < 3; n++)
                            p(i, j, k) += L[m][n] * L[n][m];
                    p(i, j, k) *= -rho;
                }
            }
        }
    }
}
