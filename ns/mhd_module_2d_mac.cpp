#include "mhd_module_2d_mac.h"

#include "base/parallel/omp/enable_openmp.h"
#include "boundary_2d_utils.h"
#include <cmath>
#include <stdexcept>

MHDModule2D::MHDModule2D(Variable2D* in_u_var, Variable2D* in_v_var)
    : m_uVar(in_u_var)
    , m_vVar(in_v_var)
{
    if (m_uVar == nullptr || m_vVar == nullptr)
        throw std::runtime_error("MHDModule2D: u/v variable2d is null");
    if (m_uVar->geometry == nullptr || m_vVar->geometry == nullptr)
        throw std::runtime_error("MHDModule2D: u/v geometry is null");
    if (m_uVar->geometry != m_vVar->geometry)
        throw std::runtime_error("MHDModule2D: u/v do not share one geometry");

    Geometry2D* geo = m_uVar->geometry;
    if (!geo->is_checked)
        geo->check();
    if (geo->tree_root == nullptr || geo->tree_map.empty())
        geo->solve_prepare();

    m_domains   = geo->domains;
    m_adjacency = geo->adjacency;

    m_uFieldMap = m_uVar->field_map;
    m_vFieldMap = m_vVar->field_map;
}

MHDModule2D::~MHDModule2D() = default;

void MHDModule2D::init(Variable2D* phi_var)
{
    if (m_initialized)
        return;

    Geometry2D* geo = m_uVar->geometry;

    // Determine if phi is externally provided (with boundary conditions already configured)
    bool externalPhi = (phi_var != nullptr);

    if (externalPhi)
    {
        // Use externally provided phi variable2d (Case has configured boundary conditions)
        m_phiVar = phi_var;
    }
    else
    {
        // Create internal phi variable2d with default Neumann boundary conditions
        m_phiOwned = std::unique_ptr<Variable2D>(new Variable2D("phi"));
        m_phiOwned->set_geometry(*geo);
        m_phiVar = m_phiOwned.get();
    }

    m_jxVar = std::unique_ptr<Variable2D>(new Variable2D("jx"));
    m_jyVar = std::unique_ptr<Variable2D>(new Variable2D("jy"));
    m_jzVar = std::unique_ptr<Variable2D>(new Variable2D("jz"));

    m_jxVar->set_geometry(*geo);
    m_jyVar->set_geometry(*geo);
    m_jzVar->set_geometry(*geo);

    for (auto& domain : m_domains)
    {
        // Allocate fields for jx/jy on edges and jz at center (always internal)
        m_jxFieldStorage[domain] =
            std::unique_ptr<field2>(new field2(domain->get_nx(), domain->get_ny(), "jx_" + domain->name));
        m_jyFieldStorage[domain] =
            std::unique_ptr<field2>(new field2(domain->get_nx(), domain->get_ny(), "jy_" + domain->name));
        m_jzFieldStorage[domain] =
            std::unique_ptr<field2>(new field2(domain->get_nx(), domain->get_ny(), "jz_" + domain->name));

        m_jxVar->set_x_edge_field(domain, *m_jxFieldStorage[domain]);
        m_jyVar->set_y_edge_field(domain, *m_jyFieldStorage[domain]);
        m_jzVar->set_center_field(domain, *m_jzFieldStorage[domain]);

        if (externalPhi)
        {
            // External phi: fields already exist in the passed Variable2D, just reference them
            // No need to allocate storage or set boundary conditions
        }
        else
        {
            // Internal phi: allocate storage and set default boundary conditions
            m_phiFieldStorage[domain] =
                std::unique_ptr<field2>(new field2(domain->get_nx(), domain->get_ny(), "phi_" + domain->name));
            m_phiVar->set_center_field(domain, *m_phiFieldStorage[domain]);

            // Electric insulation (recommended): physical boundaries use Neumann.
            // For adjacented faces, keep Adjacented type.
            for (LocationType loc :
                 {LocationType::XNegative, LocationType::XPositive, LocationType::YNegative, LocationType::YPositive})
            {
                if (m_adjacency.count(domain) && m_adjacency[domain].count(loc))
                {
                    m_phiVar->set_boundary_type(domain, loc, PDEBoundaryType::Adjacented);
                }
                else
                {
                    m_phiVar->set_boundary_type(domain, loc, PDEBoundaryType::Neumann);
                }
            }

            // Zero initialize phi field
            m_phiFieldStorage[domain]->clear(0.0);
        }

        // Zero initialize jx, jy, jz fields
        m_jxFieldStorage[domain]->clear(0.0);
        m_jyFieldStorage[domain]->clear(0.0);
        m_jzFieldStorage[domain]->clear(0.0);
    }

    m_phiFieldMap = m_phiVar->field_map;
    m_jxFieldMap  = m_jxVar->field_map;
    m_jyFieldMap  = m_jyVar->field_map;
    m_jzFieldMap  = m_jzVar->field_map;

    m_phiSolver = std::unique_ptr<ConcatPoissonSolver2D>(new ConcatPoissonSolver2D(m_phiVar));

    // Cache constant parameters (avoid repeated config reads in each step).
    PhysicsConfig&       phyConfig  = PhysicsConfig::Get();
    TimeAdvancingConfig& timeConfig = TimeAdvancingConfig::Get();

    m_Bx = phyConfig.Bx;
    m_By = phyConfig.By;
    m_Bz = phyConfig.Bz;
    m_Ha = phyConfig.Ha;
    m_Re = phyConfig.Re;
    m_dt = timeConfig.dt;
    if (m_Re != 0.0)
        m_lorentzCoef = m_dt * (m_Ha * m_Ha) / m_Re;
    else
        m_lorentzCoef = 0.0;

    m_initialized = true;
}

void MHDModule2D::setTimeStep(double in_dt)
{
    m_dt = in_dt;
    if (m_Re != 0.0)
        m_lorentzCoef = m_dt * (m_Ha * m_Ha) / m_Re;
    else
        m_lorentzCoef = 0.0;
}

void MHDModule2D::solveElectricPotential()
{
    if (!m_initialized)
        throw std::runtime_error("MHDModule2D::solveElectricPotential(): module not initialized");

    // U=(u,v,w) B=(Bx,By,Bz)
    // 1. General: UxB = (vBz-wBy, wBx-uBz, uBy-vBx)
    //    div(UxB) = ∂x(vBz-wBy) + ∂y(wBx-uBz) + ∂z(uBy-vBx)
    //
    // 2. 2D Simplification (w=0, ∂/∂z=0, constant Bz):
    //    div(UxB) = ∂x(vBz) + ∂y(-uBz) + 0
    //             = Bz * (∂v/∂x - ∂u/∂y)
    if (m_Bz == 0.0)
    {
        // RHS is identically 0 in this 2D formulation; choose gauge phi=0 and skip solve.
        // Only clear phi and its buffers once (nothing writes to phi while Bz == 0).
        if (!m_phiZeroInitialized)
        {
            for (auto& domain : m_domains)
            {
                m_phiFieldMap[domain]->clear(0.0);
            }
            phys_boundary_update_phi();
            buffer_update_phi();
            m_phiZeroInitialized = true;
        }
        return;
    }
    m_phiZeroInitialized = false;

    for (auto& domain : m_domains)
    {
        field2& u   = *m_uFieldMap[domain];
        field2& v   = *m_vFieldMap[domain];
        field2& rhs = *m_phiFieldMap[domain];

        const int    nx = domain->get_nx();
        const int    ny = domain->get_ny();
        const double hx = domain->hx;
        const double hy = domain->hy;

        auto&  phi_type_map = m_phiVar->boundary_type_map[domain];
        double hx_xneg_adj  = hx;
        double hx_xpos_adj  = hx;
        double hy_yneg_adj  = hy;
        double hy_ypos_adj  = hy;
        if (const auto adj_it = m_adjacency.find(domain); adj_it != m_adjacency.end())
        {
            if (phi_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                    hx_xneg_adj = lit->second->get_hx();
            if (phi_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::XPositive); lit != adj_it->second.end())
                    hx_xpos_adj = lit->second->get_hx();
            if (phi_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                    hy_yneg_adj = lit->second->get_hy();
            if (phi_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::YPositive); lit != adj_it->second.end())
                    hy_ypos_adj = lit->second->get_hy();
        }

        double* v_xneg_buffer    = m_vVar->buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer    = m_vVar->buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer    = m_vVar->buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer    = m_vVar->buffer_map[domain][LocationType::YPositive];
        double* u_xneg_buffer    = m_uVar->buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer    = m_uVar->buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer    = m_uVar->buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer    = m_uVar->buffer_map[domain][LocationType::YPositive];
        double       xpos_yneg_corner = m_uVar->xpos_yneg_corner_map[domain];
        double       xneg_ypos_corner = m_vVar->xneg_ypos_corner_map[domain];
        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, m_uVar, m_adjacency, m_uFieldMap, m_uVar->buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, m_vVar, m_adjacency, m_vFieldMap, m_vVar->buffer_map);

        // Helper to get u at (i, j) handling boundaries safely (including (nx, ny))
        auto get_u = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(
                i, j, nx, ny, u, u_xneg_buffer, u_xpos_buffer, u_yneg_buffer, u_ypos_buffer, xpos_yneg_corner);
        };
        // Helper to get v at (i, j) handling boundaries safely (including (nx, ny))
        auto get_v = [&](int i, int j) -> double {
            if (i == nx && j == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(
                i, j, nx, ny, v, v_xneg_buffer, v_xpos_buffer, v_yneg_buffer, v_ypos_buffer, xneg_ypos_corner);
        };
        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                // Interpolate velocity to cell center before taking derivatives.
                double v_c_y_ip1 = 0.5 * (get_v(i + 1, j) + get_v(i + 1, j + 1));
                double v_c_y_im1 = 0.5 * (get_v(i - 1, j) + get_v(i - 1, j + 1));
                double u_c_x_jp1 = 0.5 * (get_u(i, j + 1) + get_u(i + 1, j + 1));
                double u_c_x_jm1 = 0.5 * (get_u(i, j - 1) + get_u(i + 1, j - 1));

                double dv_dx;
                if ((i == 0 && hx_xneg_adj != hx) || (i == nx - 1 && hx_xpos_adj != hx))
                {
                    const double v_c_i = 0.5 * (get_v(i, j) + get_v(i, j + 1));
                    const double v_on_u_right =
                        (i == nx - 1 && hx_xpos_adj != hx) ?
                            ((hx_xpos_adj * v_c_i + hx * v_c_y_ip1) / (hx + hx_xpos_adj)) :
                            (0.5 * (v_c_i + v_c_y_ip1));
                    const double v_on_u_left =
                        (i == 0 && hx_xneg_adj != hx) ?
                            ((hx * v_c_y_im1 + hx_xneg_adj * v_c_i) / (hx + hx_xneg_adj)) :
                            (0.5 * (v_c_y_im1 + v_c_i));
                    dv_dx = (v_on_u_right - v_on_u_left) / hx;
                }
                else
                {
                    dv_dx = (v_c_y_ip1 - v_c_y_im1) / (2.0 * hx);
                }

                double du_dy;
                if ((j == 0 && hy_yneg_adj != hy) || (j == ny - 1 && hy_ypos_adj != hy))
                {
                    const double u_c_j = 0.5 * (get_u(i, j) + get_u(i + 1, j));
                    const double u_on_v_top =
                        (j == ny - 1 && hy_ypos_adj != hy) ?
                            ((hy_ypos_adj * u_c_j + hy * u_c_x_jp1) / (hy + hy_ypos_adj)) :
                            (0.5 * (u_c_j + u_c_x_jp1));
                    const double u_on_v_bot =
                        (j == 0 && hy_yneg_adj != hy) ?
                            ((hy * u_c_x_jm1 + hy_yneg_adj * u_c_j) / (hy + hy_yneg_adj)) :
                            (0.5 * (u_c_x_jm1 + u_c_j));
                    du_dy = (u_on_v_top - u_on_v_bot) / hy;
                }
                else
                {
                    du_dy = (u_c_x_jp1 - u_c_x_jm1) / (2.0 * hy);
                }

                // Compute RHS = div(u x B) = Bz * (dv/dx - du/dy).
                // ConcatPoissonSolver2D::solve() solves nabla^2 phi = rhs directly
                // (applying boundary_assembly() and multiplying by hx^2 internally).
                rhs(i, j) = m_Bz * (dv_dx - du_dy);
            }
        }
    }

    phys_boundary_update_phi();

    // For pure Neumann/Periodic Poisson problems, RHS must satisfy the global solvability condition.
    if (isAllNeumannBoundary(*m_phiVar))
    {
        normalizeRhsForNeumannBc(*m_phiVar, m_domains, m_phiFieldMap);
    }

    // Solve Poisson equation; phi overwrites RHS in phi_var->field_map
    m_phiSolver->solve();
    phys_boundary_update_phi();
    buffer_update_phi();
}

void MHDModule2D::updateCurrentDensity()
{
    if (!m_initialized)
        throw std::runtime_error("MHDModule2D::updateCurrentDensity(): module not initialized");

    // Exact Bz == 0 fast path:
    // In applyLorentzForce(), jx and jy are multiplied by m_Bz == 0, so only jz = u_c*By - v_c*Bx
    // and its XNegative/YNegative ghost buffers contribute to the Lorentz force.
    if (m_Bz == 0.0)
    {
        const double by_half = 0.5 * m_By;
        const double bx_half = 0.5 * m_Bx;

        for (auto& domain : m_domains)
        {
            const field2& u  = *m_uFieldMap[domain];
            const field2& v  = *m_vFieldMap[domain];
            field2&       jz = *m_jzFieldMap[domain];

            const int nx = domain->get_nx();
            const int ny = domain->get_ny();

            const double* u_xpos_buffer = m_uVar->buffer_map[domain][LocationType::XPositive];
            const double* v_ypos_buffer = m_vVar->buffer_map[domain][LocationType::YPositive];

            if (m_Bx == 0.0)
            {
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    if (i < nx - 1)
                    {
                        for (int j = 0; j < ny; j++)
                            jz(i, j) = (u(i, j) + u(i + 1, j)) * by_half;
                    }
                    else
                    {
                        for (int j = 0; j < ny; j++)
                            jz(i, j) = (u(i, j) + u_xpos_buffer[j]) * by_half;
                    }
                }
            }
            else if (m_By == 0.0)
            {
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    for (int j = 0; j < ny - 1; j++)
                        jz(i, j) = -(v(i, j) + v(i, j + 1)) * bx_half;
                    jz(i, ny - 1) = -(v(i, ny - 1) + v_ypos_buffer[i]) * bx_half;
                }
            }
            else
            {
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    const bool last_i = (i == nx - 1);
                    for (int j = 0; j < ny; j++)
                    {
                        const double u_r = last_i ? u_xpos_buffer[j] : u(i + 1, j);
                        const double v_t = (j == ny - 1) ? v_ypos_buffer[i] : v(i, j + 1);
                        jz(i, j)         = (u(i, j) + u_r) * by_half - (v(i, j) + v_t) * bx_half;
                    }
                }
            }
        }

        buffer_update_jz_only();
        return;
    }

    for (auto& domain : m_domains)
    {
        field2& u   = *m_uFieldMap[domain];
        field2& v   = *m_vFieldMap[domain];
        field2& phi = *m_phiFieldMap[domain];

        field2& jx = *m_jxFieldMap[domain];
        field2& jy = *m_jyFieldMap[domain];
        field2& jz = *m_jzFieldMap[domain];

        const int    nx = domain->get_nx();
        const int    ny = domain->get_ny();
        const double hx = domain->hx;
        const double hy = domain->hy;

        auto&   phi_type_map    = m_phiVar->boundary_type_map[domain];
        double* phi_xneg_buffer = m_phiVar->buffer_map[domain][LocationType::XNegative];
        double* phi_yneg_buffer = m_phiVar->buffer_map[domain][LocationType::YNegative];

        double* u_xneg_buffer    = m_uVar->buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer    = m_uVar->buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer    = m_uVar->buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer    = m_uVar->buffer_map[domain][LocationType::YPositive];
        double* v_xneg_buffer    = m_vVar->buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer    = m_vVar->buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer    = m_vVar->buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer    = m_vVar->buffer_map[domain][LocationType::YPositive];
        double       xpos_yneg_corner = m_uVar->xpos_yneg_corner_map[domain];
        double       xneg_ypos_corner = m_vVar->xneg_ypos_corner_map[domain];
        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, m_uVar, m_adjacency, m_uFieldMap, m_uVar->buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, m_vVar, m_adjacency, m_vFieldMap, m_vVar->buffer_map);

        auto get_u = [&](int i_idx, int j_idx) -> double {
            if (i_idx == nx && j_idx == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(
                i_idx, j_idx, nx, ny, u, u_xneg_buffer, u_xpos_buffer, u_yneg_buffer, u_ypos_buffer, xpos_yneg_corner);
        };
        auto get_v = [&](int i_idx, int j_idx) -> double {
            if (i_idx == nx && j_idx == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(
                i_idx, j_idx, nx, ny, v, v_xneg_buffer, v_xpos_buffer, v_yneg_buffer, v_ypos_buffer, xneg_ypos_corner);
        };

        const PDEBoundaryType phi_xneg_type = phi_type_map[LocationType::XNegative];
        const PDEBoundaryType phi_yneg_type = phi_type_map[LocationType::YNegative];
        double                hx_xneg_adj   = hx;
        double                hy_yneg_adj   = hy;
        double                hx_xneg_seam  = hx;
        double                hy_yneg_seam  = hy;
        if (const auto adj_it = m_adjacency.find(domain); adj_it != m_adjacency.end())
        {
            if (phi_xneg_type == PDEBoundaryType::Adjacented)
            {
                if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                {
                    hx_xneg_adj  = lit->second->get_hx();
                    hx_xneg_seam = (hx_xneg_adj == hx) ? hx : (0.5 * (hx + hx_xneg_adj));
                }
            }
            if (phi_yneg_type == PDEBoundaryType::Adjacented)
            {
                if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                {
                    hy_yneg_adj  = lit->second->get_hy();
                    hy_yneg_seam = (hy_yneg_adj == hy) ? hy : (0.5 * (hy + hy_yneg_adj));
                }
            }
        }

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                // Jx at XFace (collocated with u)
                double dphi_dx = 0.0;
                if (i == 0 && phi_xneg_type == PDEBoundaryType::Neumann)
                {
                    dphi_dx = phi_xneg_buffer[j];
                }
                else if (i == 0 && phi_xneg_type == PDEBoundaryType::Dirichlet)
                {
                    dphi_dx = 2.0 * (phi(i, j) - phi_xneg_buffer[j]) / hx;
                }
                else
                {
                    const double phi_im1 = (i == 0) ? phi_xneg_buffer[j] : phi(i - 1, j);
                    const double dx_face = (i == 0 && phi_xneg_type == PDEBoundaryType::Adjacented) ? hx_xneg_seam : hx;
                    dphi_dx              = (phi(i, j) - phi_im1) / dx_face;
                }
                double v_on_u;
                if (i == 0 && phi_xneg_type == PDEBoundaryType::Adjacented && hx_xneg_adj != hx)
                {
                    const double v_c_im1 = 0.5 * (get_v(-1, j) + get_v(-1, j + 1));
                    const double v_c_i   = 0.5 * (get_v(0, j) + get_v(0, j + 1));
                    v_on_u               = (hx * v_c_im1 + hx_xneg_adj * v_c_i) / (hx + hx_xneg_adj);
                }
                else
                {
                    v_on_u = 0.25 * (get_v(i - 1, j) + get_v(i, j) + get_v(i - 1, j + 1) + get_v(i, j + 1));
                }
                jx(i, j) = -dphi_dx + v_on_u * m_Bz;

                // Jy at YFace (collocated with v)
                double dphi_dy = 0.0;
                if (j == 0 && phi_yneg_type == PDEBoundaryType::Neumann)
                {
                    dphi_dy = phi_yneg_buffer[i];
                }
                else if (j == 0 && phi_yneg_type == PDEBoundaryType::Dirichlet)
                {
                    dphi_dy = 2.0 * (phi(i, j) - phi_yneg_buffer[i]) / hy;
                }
                else
                {
                    const double phi_jm1 = (j == 0) ? phi_yneg_buffer[i] : phi(i, j - 1);
                    const double dy_face = (j == 0 && phi_yneg_type == PDEBoundaryType::Adjacented) ? hy_yneg_seam : hy;
                    dphi_dy              = (phi(i, j) - phi_jm1) / dy_face;
                }
                double u_on_v;
                if (j == 0 && phi_yneg_type == PDEBoundaryType::Adjacented && hy_yneg_adj != hy)
                {
                    const double u_c_jm1 = 0.5 * (get_u(i, -1) + get_u(i + 1, -1));
                    const double u_c_j   = 0.5 * (get_u(i, 0) + get_u(i + 1, 0));
                    u_on_v               = (hy * u_c_jm1 + hy_yneg_adj * u_c_j) / (hy + hy_yneg_adj);
                }
                else
                {
                    u_on_v = 0.25 * (get_u(i, j - 1) + get_u(i + 1, j - 1) + get_u(i, j) + get_u(i + 1, j));
                }
                jy(i, j) = -dphi_dy - u_on_v * m_Bz;

                // Jz at center
                double u_c = 0.5 * (get_u(i, j) + get_u(i + 1, j));
                double v_c = 0.5 * (get_v(i, j) + get_v(i, j + 1));
                jz(i, j)   = u_c * m_By - v_c * m_Bx;
            }
        }
    }

    buffer_update_j();
}

void MHDModule2D::applyLorentzForce()
{
    if (!m_initialized)
        throw std::runtime_error("MHDModule2D::applyLorentzForce(): module not initialized");

    if (m_Re == 0.0)
        throw std::runtime_error("MHDModule2D::applyLorentzForce(): Re is zero");

    if (m_lorentzCoef == 0.0)
        return;

    // Exact Bz == 0 fast path: Fx_u = -jz_on_u * By, Fy_v = jz_on_v * Bx
    if (m_Bz == 0.0)
    {
        const double coef_u = -0.5 * m_lorentzCoef * m_By;
        const double coef_v = 0.5 * m_lorentzCoef * m_Bx;

        for (auto& domain : m_domains)
        {
            field2&       u  = *m_uFieldMap[domain];
            field2&       v  = *m_vFieldMap[domain];
            const field2& jz = *m_jzFieldMap[domain];

            const int    nx = domain->get_nx();
            const int    ny = domain->get_ny();
            const double hx = domain->get_hx();
            const double hy = domain->get_hy();

            double hx_xneg_adj = hx;
            double hy_yneg_adj = hy;
            if (const auto adj_it = m_adjacency.find(domain); adj_it != m_adjacency.end())
            {
                if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                    hx_xneg_adj = lit->second->get_hx();
                if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                    hy_yneg_adj = lit->second->get_hy();
            }

            if (coef_u != 0.0)
            {
                const double* jz_xneg_buffer = m_jzVar->buffer_map[domain][LocationType::XNegative];
                const double  w_xneg_prev    = (hx_xneg_adj == hx) ? 0.5 : (hx / (hx + hx_xneg_adj));
                const double  w_xneg_curr    = (hx_xneg_adj == hx) ? 0.5 : (hx_xneg_adj / (hx + hx_xneg_adj));
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    if (i == 0)
                    {
                        if (hx_xneg_adj != hx)
                        {
                            for (int j = 0; j < ny; j++)
                                u(0, j) += (2.0 * coef_u) * (w_xneg_prev * jz_xneg_buffer[j] + w_xneg_curr * jz(0, j));
                        }
                        else
                        {
                            for (int j = 0; j < ny; j++)
                                u(0, j) += coef_u * (jz_xneg_buffer[j] + jz(0, j));
                        }
                    }
                    else
                    {
                        for (int j = 0; j < ny; j++)
                            u(i, j) += coef_u * (jz(i - 1, j) + jz(i, j));
                    }
                }
            }

            if (coef_v != 0.0)
            {
                const double* jz_yneg_buffer = m_jzVar->buffer_map[domain][LocationType::YNegative];
                const double  w_yneg_prev    = (hy_yneg_adj == hy) ? 0.5 : (hy / (hy + hy_yneg_adj));
                const double  w_yneg_curr    = (hy_yneg_adj == hy) ? 0.5 : (hy_yneg_adj / (hy + hy_yneg_adj));
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    if (hy_yneg_adj != hy)
                        v(i, 0) += (2.0 * coef_v) * (w_yneg_prev * jz_yneg_buffer[i] + w_yneg_curr * jz(i, 0));
                    else
                        v(i, 0) += coef_v * (jz_yneg_buffer[i] + jz(i, 0));
                    for (int j = 1; j < ny; j++)
                        v(i, j) += coef_v * (jz(i, j - 1) + jz(i, j));
                }
            }
        }
        return;
    }

    for (auto& domain : m_domains)
    {
        field2& u = *m_uFieldMap[domain];
        field2& v = *m_vFieldMap[domain];

        field2& jx = *m_jxFieldMap[domain];
        field2& jy = *m_jyFieldMap[domain];
        field2& jz = *m_jzFieldMap[domain];

        const int nx = domain->get_nx();
        const int ny = domain->get_ny();

        double* jx_xneg_buffer = m_jxVar->buffer_map[domain][LocationType::XNegative];
        double* jx_xpos_buffer = m_jxVar->buffer_map[domain][LocationType::XPositive];
        double* jx_yneg_buffer = m_jxVar->buffer_map[domain][LocationType::YNegative];
        double* jx_ypos_buffer = m_jxVar->buffer_map[domain][LocationType::YPositive];

        double* jy_xneg_buffer = m_jyVar->buffer_map[domain][LocationType::XNegative];
        double* jy_xpos_buffer = m_jyVar->buffer_map[domain][LocationType::XPositive];
        double* jy_yneg_buffer = m_jyVar->buffer_map[domain][LocationType::YNegative];
        double* jy_ypos_buffer = m_jyVar->buffer_map[domain][LocationType::YPositive];

        double* jz_xneg_buffer = m_jzVar->buffer_map[domain][LocationType::XNegative];
        double* jz_yneg_buffer = m_jzVar->buffer_map[domain][LocationType::YNegative];

        const double jx_xpos_yneg_corner = m_jxVar->xpos_yneg_corner_map[domain];
        const double jy_xneg_ypos_corner = m_jyVar->xneg_ypos_corner_map[domain];

        auto get_jx = [&](int i_idx, int j_idx) -> double {
            return get_u_with_boundary(i_idx,
                                       j_idx,
                                       nx,
                                       ny,
                                       jx,
                                       jx_xneg_buffer,
                                       jx_xpos_buffer,
                                       jx_yneg_buffer,
                                       jx_ypos_buffer,
                                       jx_xpos_yneg_corner);
        };
        auto get_jy = [&](int i_idx, int j_idx) -> double {
            return get_v_with_boundary(i_idx,
                                       j_idx,
                                       nx,
                                       ny,
                                       jy,
                                       jy_xneg_buffer,
                                       jy_xpos_buffer,
                                       jy_yneg_buffer,
                                       jy_ypos_buffer,
                                       jy_xneg_ypos_corner);
        };
        auto get_jz = [&](int i_idx, int j_idx) -> double {
            if (i_idx < 0)
            {
                int jj = (j_idx < 0) ? 0 : (j_idx >= ny ? ny - 1 : j_idx);
                return jz_xneg_buffer[jj];
            }
            if (j_idx < 0)
            {
                int ii = (i_idx < 0) ? 0 : (i_idx >= nx ? nx - 1 : i_idx);
                return jz_yneg_buffer[ii];
            }
            int ii = (i_idx < 0) ? 0 : (i_idx >= nx ? nx - 1 : i_idx);
            int jj = (j_idx < 0) ? 0 : (j_idx >= ny ? ny - 1 : j_idx);
            return jz(ii, jj);
        };

        // Interpolate J to edges and add Lorentz force to predicted velocity.
        // NOTE: At this point in NS predictor step, u/v have been swapped to u_temp/v_temp already.
        // We directly add to current u/v fields.
        const double hx          = domain->get_hx();
        const double hy          = domain->get_hy();
        double       hx_xneg_adj = hx;
        double       hy_yneg_adj = hy;
        if (const auto adj_it = m_adjacency.find(domain); adj_it != m_adjacency.end())
        {
            if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                hx_xneg_adj = lit->second->get_hx();
            if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                hy_yneg_adj = lit->second->get_hy();
        }
        const double w_xneg_prev = (hx_xneg_adj == hx) ? 0.5 : (hx / (hx + hx_xneg_adj));
        const double w_xneg_curr = (hx_xneg_adj == hx) ? 0.5 : (hx_xneg_adj / (hx + hx_xneg_adj));
        const double w_yneg_prev = (hy_yneg_adj == hy) ? 0.5 : (hy / (hy + hy_yneg_adj));
        const double w_yneg_curr = (hy_yneg_adj == hy) ? 0.5 : (hy_yneg_adj / (hy + hy_yneg_adj));

        // u on XEdge: Fx = Jy*Bz - Jz*By at XFace
        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                double jy_on_u;
                double jz_on_u;
                if (i == 0 && hx_xneg_adj != hx)
                {
                    jy_on_u = w_xneg_prev * (0.5 * (get_jy(-1, j) + get_jy(-1, j + 1))) +
                              w_xneg_curr * (0.5 * (get_jy(0, j) + get_jy(0, j + 1)));
                    jz_on_u = w_xneg_prev * get_jz(-1, j) + w_xneg_curr * get_jz(0, j);
                }
                else
                {
                    jy_on_u = 0.25 * (get_jy(i - 1, j) + get_jy(i, j) + get_jy(i - 1, j + 1) + get_jy(i, j + 1));
                    jz_on_u = 0.5 * (get_jz(i - 1, j) + get_jz(i, j));
                }
                double Fx_u = jy_on_u * m_Bz - jz_on_u * m_By;
                u(i, j) += m_lorentzCoef * Fx_u;
            }
        }

        // v on YEdge: Fy = Jz*Bx - Jx*Bz at YFace
        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                double jx_on_v;
                double jz_on_v;
                if (j == 0 && hy_yneg_adj != hy)
                {
                    jx_on_v = w_yneg_prev * (0.5 * (get_jx(i, -1) + get_jx(i + 1, -1))) +
                              w_yneg_curr * (0.5 * (get_jx(i, 0) + get_jx(i + 1, 0)));
                    jz_on_v = w_yneg_prev * get_jz(i, -1) + w_yneg_curr * get_jz(i, 0);
                }
                else
                {
                    jx_on_v = 0.25 * (get_jx(i, j - 1) + get_jx(i + 1, j - 1) + get_jx(i, j) + get_jx(i + 1, j));
                    jz_on_v = 0.5 * (get_jz(i, j - 1) + get_jz(i, j));
                }
                double Fy_v = jz_on_v * m_Bx - jx_on_v * m_Bz;
                v(i, j) += m_lorentzCoef * Fy_v;
            }
        }
    }
}

bool MHDModule2D::computeLorentzAcceleration(std::unordered_map<Domain2DUniform*, field2*>& fx_map,
                                             std::unordered_map<Domain2DUniform*, field2*>& fy_map) const
{
    if (!m_initialized)
        throw std::runtime_error("MHDModule2D::computeLorentzAcceleration(): module not initialized");

    if (m_Re == 0.0)
        throw std::runtime_error("MHDModule2D::computeLorentzAcceleration(): Re is zero");

    const double accel_coef = (m_Ha * m_Ha) / m_Re;
    if (accel_coef == 0.0)
        return false;

    // Exact Bz == 0 fast path: Fx_u = -jz_on_u * By, Fy_v = jz_on_v * Bx
    if (m_Bz == 0.0)
    {
        const double coef_u = -0.5 * accel_coef * m_By;
        const double coef_v = 0.5 * accel_coef * m_Bx;
        if (coef_u == 0.0 && coef_v == 0.0)
            return false;

        for (auto* domain : m_domains)
        {
            field2&       fx = *fx_map.at(domain);
            field2&       fy = *fy_map.at(domain);
            const field2& jz = *m_jzFieldMap.at(domain);

            const int    nx = domain->get_nx();
            const int    ny = domain->get_ny();
            const double hx = domain->get_hx();
            const double hy = domain->get_hy();

            double hx_xneg_adj = hx;
            double hy_yneg_adj = hy;
            if (const auto adj_it = m_adjacency.find(domain); adj_it != m_adjacency.end())
            {
                if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                    hx_xneg_adj = lit->second->get_hx();
                if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                    hy_yneg_adj = lit->second->get_hy();
            }

            if (coef_u != 0.0)
            {
                const double* jz_xneg_buffer = m_jzVar->buffer_map.at(domain).at(LocationType::XNegative);
                const double  w_xneg_prev    = (hx_xneg_adj == hx) ? 0.5 : (hx / (hx + hx_xneg_adj));
                const double  w_xneg_curr    = (hx_xneg_adj == hx) ? 0.5 : (hx_xneg_adj / (hx + hx_xneg_adj));
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    if (i == 0)
                    {
                        if (hx_xneg_adj != hx)
                        {
                            for (int j = 0; j < ny; j++)
                                fx(0, j) = (2.0 * coef_u) * (w_xneg_prev * jz_xneg_buffer[j] + w_xneg_curr * jz(0, j));
                        }
                        else
                        {
                            for (int j = 0; j < ny; j++)
                                fx(0, j) = coef_u * (jz_xneg_buffer[j] + jz(0, j));
                        }
                    }
                    else
                    {
                        for (int j = 0; j < ny; j++)
                            fx(i, j) = coef_u * (jz(i - 1, j) + jz(i, j));
                    }
                }
            }
            else
            {
                fx.clear(0.0);
            }

            if (coef_v != 0.0)
            {
                const double* jz_yneg_buffer = m_jzVar->buffer_map.at(domain).at(LocationType::YNegative);
                const double  w_yneg_prev    = (hy_yneg_adj == hy) ? 0.5 : (hy / (hy + hy_yneg_adj));
                const double  w_yneg_curr    = (hy_yneg_adj == hy) ? 0.5 : (hy_yneg_adj / (hy + hy_yneg_adj));
                OPENMP_PARALLEL_FOR(if (nx * ny >= 32768))
                for (int i = 0; i < nx; i++)
                {
                    if (hy_yneg_adj != hy)
                        fy(i, 0) = (2.0 * coef_v) * (w_yneg_prev * jz_yneg_buffer[i] + w_yneg_curr * jz(i, 0));
                    else
                        fy(i, 0) = coef_v * (jz_yneg_buffer[i] + jz(i, 0));
                    for (int j = 1; j < ny; j++)
                        fy(i, j) = coef_v * (jz(i, j - 1) + jz(i, j));
                }
            }
            else
            {
                fy.clear(0.0);
            }
        }
        return true;
    }

    for (auto* domain : m_domains)
    {
        field2& fx = *fx_map.at(domain);
        field2& fy = *fy_map.at(domain);

        const field2& jx = *m_jxFieldMap.at(domain);
        const field2& jy = *m_jyFieldMap.at(domain);
        const field2& jz = *m_jzFieldMap.at(domain);

        const int nx = domain->get_nx();
        const int ny = domain->get_ny();

        const auto& jx_bufs        = m_jxVar->buffer_map.at(domain);
        double*     jx_xneg_buffer = jx_bufs.at(LocationType::XNegative);
        double*     jx_xpos_buffer = jx_bufs.at(LocationType::XPositive);
        double*     jx_yneg_buffer = jx_bufs.at(LocationType::YNegative);
        double*     jx_ypos_buffer = jx_bufs.at(LocationType::YPositive);

        const auto& jy_bufs        = m_jyVar->buffer_map.at(domain);
        double*     jy_xneg_buffer = jy_bufs.at(LocationType::XNegative);
        double*     jy_xpos_buffer = jy_bufs.at(LocationType::XPositive);
        double*     jy_yneg_buffer = jy_bufs.at(LocationType::YNegative);
        double*     jy_ypos_buffer = jy_bufs.at(LocationType::YPositive);

        const auto&   jz_bufs        = m_jzVar->buffer_map.at(domain);
        const double* jz_xneg_buffer = jz_bufs.at(LocationType::XNegative);
        const double* jz_yneg_buffer = jz_bufs.at(LocationType::YNegative);

        const auto   jx_corner_it        = m_jxVar->xpos_yneg_corner_map.find(domain);
        const double jx_xpos_yneg_corner = (jx_corner_it != m_jxVar->xpos_yneg_corner_map.end()) ? jx_corner_it->second : 0.0;
        const auto   jy_corner_it        = m_jyVar->xneg_ypos_corner_map.find(domain);
        const double jy_xneg_ypos_corner = (jy_corner_it != m_jyVar->xneg_ypos_corner_map.end()) ? jy_corner_it->second : 0.0;

        auto get_jx = [&](int i_idx, int j_idx) -> double {
            return get_u_with_boundary(i_idx,
                                       j_idx,
                                       nx,
                                       ny,
                                       jx,
                                       jx_xneg_buffer,
                                       jx_xpos_buffer,
                                       jx_yneg_buffer,
                                       jx_ypos_buffer,
                                       jx_xpos_yneg_corner);
        };
        auto get_jy = [&](int i_idx, int j_idx) -> double {
            return get_v_with_boundary(i_idx,
                                       j_idx,
                                       nx,
                                       ny,
                                       jy,
                                       jy_xneg_buffer,
                                       jy_xpos_buffer,
                                       jy_yneg_buffer,
                                       jy_ypos_buffer,
                                       jy_xneg_ypos_corner);
        };
        auto get_jz = [&](int i_idx, int j_idx) -> double {
            if (i_idx < 0)
            {
                int jj = (j_idx < 0) ? 0 : (j_idx >= ny ? ny - 1 : j_idx);
                return jz_xneg_buffer[jj];
            }
            if (j_idx < 0)
            {
                int ii = (i_idx < 0) ? 0 : (i_idx >= nx ? nx - 1 : i_idx);
                return jz_yneg_buffer[ii];
            }
            int ii = (i_idx < 0) ? 0 : (i_idx >= nx ? nx - 1 : i_idx);
            int jj = (j_idx < 0) ? 0 : (j_idx >= ny ? ny - 1 : j_idx);
            return jz(ii, jj);
        };

        const double hx          = domain->get_hx();
        const double hy          = domain->get_hy();
        double       hx_xneg_adj = hx;
        double       hy_yneg_adj = hy;
        if (const auto adj_it = m_adjacency.find(domain); adj_it != m_adjacency.end())
        {
            if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                hx_xneg_adj = lit->second->get_hx();
            if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                hy_yneg_adj = lit->second->get_hy();
        }
        const double w_xneg_prev = (hx_xneg_adj == hx) ? 0.5 : (hx / (hx + hx_xneg_adj));
        const double w_xneg_curr = (hx_xneg_adj == hx) ? 0.5 : (hx_xneg_adj / (hx + hx_xneg_adj));
        const double w_yneg_prev = (hy_yneg_adj == hy) ? 0.5 : (hy / (hy + hy_yneg_adj));
        const double w_yneg_curr = (hy_yneg_adj == hy) ? 0.5 : (hy_yneg_adj / (hy + hy_yneg_adj));

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                double jy_on_u;
                double jz_on_u;
                if (i == 0 && hx_xneg_adj != hx)
                {
                    jy_on_u = w_xneg_prev * (0.5 * (get_jy(-1, j) + get_jy(-1, j + 1))) +
                              w_xneg_curr * (0.5 * (get_jy(0, j) + get_jy(0, j + 1)));
                    jz_on_u = w_xneg_prev * get_jz(-1, j) + w_xneg_curr * get_jz(0, j);
                }
                else
                {
                    jy_on_u = 0.25 * (get_jy(i - 1, j) + get_jy(i, j) + get_jy(i - 1, j + 1) + get_jy(i, j + 1));
                    jz_on_u = 0.5 * (get_jz(i - 1, j) + get_jz(i, j));
                }
                double Fx_u = jy_on_u * m_Bz - jz_on_u * m_By;
                fx(i, j)    = accel_coef * Fx_u;
            }
        }

        OPENMP_PARALLEL_FOR()
        for (int i = 0; i < nx; i++)
        {
            for (int j = 0; j < ny; j++)
            {
                double jx_on_v;
                double jz_on_v;
                if (j == 0 && hy_yneg_adj != hy)
                {
                    jx_on_v = w_yneg_prev * (0.5 * (get_jx(i, -1) + get_jx(i + 1, -1))) +
                              w_yneg_curr * (0.5 * (get_jx(i, 0) + get_jx(i + 1, 0)));
                    jz_on_v = w_yneg_prev * get_jz(i, -1) + w_yneg_curr * get_jz(i, 0);
                }
                else
                {
                    jx_on_v = 0.25 * (get_jx(i, j - 1) + get_jx(i + 1, j - 1) + get_jx(i, j) + get_jx(i + 1, j));
                    jz_on_v = 0.5 * (get_jz(i, j - 1) + get_jz(i, j));
                }
                double Fy_v = jz_on_v * m_Bx - jx_on_v * m_Bz;
                fy(i, j)    = accel_coef * Fy_v;
            }
        }
    }
    return true;
}

void MHDModule2D::buffer_update_jz_only()
{
    for (auto& domain : m_domains)
    {
        if (!m_jzVar || !m_jzVar->buffer_map.count(domain))
            continue;

        field2& jz         = *m_jzFieldMap[domain];
        auto&   jz_buf_map = m_jzVar->buffer_map[domain];
        auto    adj_it     = m_adjacency.find(domain);

        if (jz_buf_map.count(LocationType::XNegative))
        {
            double* buf = jz_buf_map[LocationType::XNegative];
            if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::XNegative))
            {
                Domain2DUniform* adj_domain = adj_it->second.at(LocationType::XNegative);
                field2&          adj_jz     = *m_jzFieldMap[adj_domain];
                const int        adj_nx     = adj_jz.get_nx();
                copy_x_to_buffer(buf, adj_jz, adj_nx - 1);
            }
            else
            {
                copy_x_to_buffer(buf, jz, 0);
            }
        }

        if (jz_buf_map.count(LocationType::YNegative))
        {
            double* buf = jz_buf_map[LocationType::YNegative];
            if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::YNegative))
            {
                Domain2DUniform* adj_domain = adj_it->second.at(LocationType::YNegative);
                field2&          adj_jz     = *m_jzFieldMap[adj_domain];
                const int        adj_ny     = adj_jz.get_ny();
                copy_y_to_buffer(buf, adj_jz, adj_ny - 1);
            }
            else
            {
                copy_y_to_buffer(buf, jz, 0);
            }
        }
    }
}

void MHDModule2D::buffer_update_j()
{
    for (auto& domain : m_domains)
    {
        field2& u   = *m_uFieldMap[domain];
        field2& v   = *m_vFieldMap[domain];
        field2& phi = *m_phiFieldMap[domain];

        field2& jx = *m_jxFieldMap[domain];
        field2& jy = *m_jyFieldMap[domain];
        field2& jz = *m_jzFieldMap[domain];

        const int    nx = domain->get_nx();
        const int    ny = domain->get_ny();
        const double hx = domain->hx;
        const double hy = domain->hy;

        double* phi_xneg_buffer = m_phiVar->buffer_map[domain][LocationType::XNegative];
        double* phi_yneg_buffer = m_phiVar->buffer_map[domain][LocationType::YNegative];

        double* u_xneg_buffer    = m_uVar->buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer    = m_uVar->buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer    = m_uVar->buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer    = m_uVar->buffer_map[domain][LocationType::YPositive];
        double* v_xneg_buffer    = m_vVar->buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer    = m_vVar->buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer    = m_vVar->buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer    = m_vVar->buffer_map[domain][LocationType::YPositive];
        double       xpos_yneg_corner = m_uVar->xpos_yneg_corner_map[domain];
        double       xneg_ypos_corner = m_vVar->xneg_ypos_corner_map[domain];
        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, m_uVar, m_adjacency, m_uFieldMap, m_uVar->buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, m_vVar, m_adjacency, m_vFieldMap, m_vVar->buffer_map);

        auto& u_type_map   = m_uVar->boundary_type_map[domain];
        auto& v_type_map   = m_vVar->boundary_type_map[domain];
        auto& phi_type_map = m_phiVar->boundary_type_map[domain];

        double* phi_xpos_buffer = m_phiVar->buffer_map[domain][LocationType::XPositive];
        double* phi_ypos_buffer = m_phiVar->buffer_map[domain][LocationType::YPositive];

        auto get_u = [&](int i_idx, int j_idx) -> double {
            if (i_idx == nx && j_idx == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(
                i_idx, j_idx, nx, ny, u, u_xneg_buffer, u_xpos_buffer, u_yneg_buffer, u_ypos_buffer, xpos_yneg_corner);
        };
        auto get_v = [&](int i_idx, int j_idx) -> double {
            if (i_idx == nx && j_idx == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(
                i_idx, j_idx, nx, ny, v, v_xneg_buffer, v_xpos_buffer, v_yneg_buffer, v_ypos_buffer, xneg_ypos_corner);
        };
        auto nearest_phi_row = [&](int j_face) -> int {
            if (j_face < 0)
                return 0;
            if (j_face >= ny)
                return ny - 1;
            return j_face;
        };
        auto nearest_phi_col = [&](int i_face) -> int {
            if (i_face < 0)
                return 0;
            if (i_face >= nx)
                return nx - 1;
            return i_face;
        };
        auto phi_aux_xneg = [&](int j_aux) -> double {
            // Raw phi buffers on physical Dirichlet/Neumann sides store BC data
            // (value or normal derivative), not a ghost-center scalar.
            // Reconstruct the left ghost-center scalar before taking tangential
            // differences on jy_xneg_buffer or other outer auxiliary lines.
            const PDEBoundaryType bc = phi_type_map[LocationType::XNegative];
            if (bc == PDEBoundaryType::Adjacented || bc == PDEBoundaryType::Periodic)
                return phi_xneg_buffer[j_aux];
            if (bc == PDEBoundaryType::Dirichlet)
                return 2.0 * phi_xneg_buffer[j_aux] - phi(0, j_aux);
            if (bc == PDEBoundaryType::Neumann)
                return phi(0, j_aux) - phi_xneg_buffer[j_aux] * hx;
            return phi_xneg_buffer[j_aux];
        };
        auto phi_aux_xpos = [&](int j_aux) -> double {
            const PDEBoundaryType bc = phi_type_map[LocationType::XPositive];
            if (bc == PDEBoundaryType::Adjacented || bc == PDEBoundaryType::Periodic)
                return phi_xpos_buffer[j_aux];
            if (bc == PDEBoundaryType::Dirichlet)
                return 2.0 * phi_xpos_buffer[j_aux] - phi(nx - 1, j_aux);
            if (bc == PDEBoundaryType::Neumann)
                return phi(nx - 1, j_aux) + phi_xpos_buffer[j_aux] * hx;
            return phi_xpos_buffer[j_aux];
        };
        auto phi_aux_yneg = [&](int i_aux) -> double {
            // Symmetric to phi_aux_xneg(): rebuild the bottom ghost-center scalar
            // before using phi on jx_yneg_buffer or other outer auxiliary lines.
            const PDEBoundaryType bc = phi_type_map[LocationType::YNegative];
            if (bc == PDEBoundaryType::Adjacented || bc == PDEBoundaryType::Periodic)
                return phi_yneg_buffer[i_aux];
            if (bc == PDEBoundaryType::Dirichlet)
                return 2.0 * phi_yneg_buffer[i_aux] - phi(i_aux, 0);
            if (bc == PDEBoundaryType::Neumann)
                return phi(i_aux, 0) - phi_yneg_buffer[i_aux] * hy;
            return phi_yneg_buffer[i_aux];
        };
        auto phi_aux_ypos = [&](int i_aux) -> double {
            const PDEBoundaryType bc = phi_type_map[LocationType::YPositive];
            if (bc == PDEBoundaryType::Adjacented || bc == PDEBoundaryType::Periodic)
                return phi_ypos_buffer[i_aux];
            if (bc == PDEBoundaryType::Dirichlet)
                return 2.0 * phi_ypos_buffer[i_aux] - phi(i_aux, ny - 1);
            if (bc == PDEBoundaryType::Neumann)
                return phi(i_aux, ny - 1) + phi_ypos_buffer[i_aux] * hy;
            return phi_ypos_buffer[i_aux];
        };
        auto get_phi_aux = [&](int i_idx, int j_idx) -> double {
            if (i_idx >= 0 && i_idx < nx && j_idx >= 0 && j_idx < ny)
                return phi(i_idx, j_idx);
            if (i_idx < 0)
                return phi_aux_xneg(nearest_phi_row(j_idx));
            if (i_idx >= nx)
                return phi_aux_xpos(nearest_phi_row(j_idx));
            if (j_idx < 0)
                return phi_aux_yneg(nearest_phi_col(i_idx));
            return phi_aux_ypos(nearest_phi_col(i_idx));
        };
        auto u_aux_xneg = [&](int j_aux) -> double {
            // Left-side auxiliary value used by:
            //   1) jy_xneg_buffer[0];
            //   2) the left-top jy corner.
            // Case 1 only happens when XNegative is not Adjacented.
            // Case 2 can still happen when XNegative is Adjacented but YPositive is physical,
            // so keep the Adjacented branch for that mixed corner case.
            // On a physical/Periodic XNegative side, the boundary-maintained value is stored
            // in field column i=0, not in u_xneg_buffer.
            if (u_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                return u_xneg_buffer[j_aux];
            return u(0, j_aux);
        };
        auto v_aux_yneg = [&](int i_aux) -> double {
            // Bottom-side auxiliary value used by:
            //   1) jx_yneg_buffer[0];
            //   2) the right-bottom jx corner.
            // Case 1 only happens when YNegative is not Adjacented.
            // Case 2 can still happen when YNegative is Adjacented but XPositive is physical,
            // so keep the Adjacented branch for that mixed corner case.
            // On a physical/Periodic YNegative side, the boundary-maintained value is stored
            // in field row j=0, not in v_yneg_buffer.
            if (v_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                return v_yneg_buffer[i_aux];
            return v(i_aux, 0);
        };
        auto   adj_it       = m_adjacency.find(domain);
        double hx_xneg_adj  = hx;
        double hx_xpos_adj  = hx;
        double hy_yneg_adj  = hy;
        double hy_ypos_adj  = hy;
        if (adj_it != m_adjacency.end())
        {
            if (phi_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::XNegative); lit != adj_it->second.end())
                    hx_xneg_adj = lit->second->get_hx();
            if (phi_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::XPositive); lit != adj_it->second.end())
                    hx_xpos_adj = lit->second->get_hx();
            if (phi_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::YNegative); lit != adj_it->second.end())
                    hy_yneg_adj = lit->second->get_hy();
            if (phi_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
                if (const auto lit = adj_it->second.find(LocationType::YPositive); lit != adj_it->second.end())
                    hy_ypos_adj = lit->second->get_hy();
        }
        const double hx_xneg_seam = (hx_xneg_adj == hx) ? hx : (0.5 * (hx + hx_xneg_adj));
        const double hx_xpos_seam = (hx_xpos_adj == hx) ? hx : (0.5 * (hx + hx_xpos_adj));
        const double hy_yneg_seam = (hy_yneg_adj == hy) ? hy : (0.5 * (hy + hy_yneg_adj));
        const double hy_ypos_seam = (hy_ypos_adj == hy) ? hy : (0.5 * (hy + hy_ypos_adj));

        auto calc_v_on_u = [&](int i_face, int j_face) -> double {
            // Only three jx boundary points are actually read later by applyLorentzForce():
            //   jx_yneg_buffer[0]      -> calc_jx_face(0,  -1)
            //   jx_xpos_buffer[ny - 1] -> calc_jx_face(nx, ny - 1)
            //   jx_xpos_yneg_corner    -> calc_jx_face(nx, -1)
            // These are the actual outer auxiliary points queried by applyLorentzForce().
            // Use a direct diagonal average of those two auxiliary values. When one side
            // does not maintain a physical buffer (notably v on YNegative), supplement the
            // needed auxiliary point from the boundary-maintained field value first.
            // Other outer endpoints such as jx_xneg_buffer[ny - 1] / jx_ypos_buffer[0]
            // are not queried by applyLorentzForce(), so keep their generic auxiliary
            // semantics instead of imposing an extra closure.
            if (i_face == 0 && j_face == -1)
                return 0.5 * (v_xneg_buffer[0] + v_aux_yneg(0));
            if (i_face == nx && j_face == -1)
                return 0.5 * (v_xpos_buffer[0] + v_aux_yneg(nx - 1));
            if (i_face == 0 && hx_xneg_adj != hx)
            {
                const double v_c_im1 = 0.5 * (get_v(-1, j_face) + get_v(-1, j_face + 1));
                const double v_c_i   = 0.5 * (get_v(0, j_face) + get_v(0, j_face + 1));
                return (hx * v_c_im1 + hx_xneg_adj * v_c_i) / (hx + hx_xneg_adj);
            }
            if (i_face == nx && hx_xpos_adj != hx)
            {
                const double v_c_im1 = 0.5 * (get_v(nx - 1, j_face) + get_v(nx - 1, j_face + 1));
                const double v_c_i   = 0.5 * (get_v(nx, j_face) + get_v(nx, j_face + 1));
                return (hx_xpos_adj * v_c_im1 + hx * v_c_i) / (hx + hx_xpos_adj);
            }
            return 0.25 * (get_v(i_face - 1, j_face) + get_v(i_face, j_face) + get_v(i_face - 1, j_face + 1) +
                           get_v(i_face, j_face + 1));
        };
        auto calc_u_on_v = [&](int i_face, int j_face) -> double {
            // Symmetric to calc_v_on_u(): the two jy dual-boundary endpoints plus the
            // left-top jy corner use a direct diagonal average of the two actual
            // auxiliary values. When XNegative has no physical buffer for u, supplement
            // that outer auxiliary point from the maintained field value.
            // The remaining outer endpoints stay generic.
            if (i_face == -1 && j_face == 0)
                return 0.5 * (u_aux_xneg(0) + u_yneg_buffer[0]);
            if (i_face == -1 && j_face == ny)
                return 0.5 * (u_aux_xneg(ny - 1) + u_ypos_buffer[0]);
            if (j_face == 0 && hy_yneg_adj != hy)
            {
                const double u_c_jm1 = 0.5 * (get_u(i_face, -1) + get_u(i_face + 1, -1));
                const double u_c_j   = 0.5 * (get_u(i_face, 0) + get_u(i_face + 1, 0));
                return (hy * u_c_jm1 + hy_yneg_adj * u_c_j) / (hy + hy_yneg_adj);
            }
            if (j_face == ny && hy_ypos_adj != hy)
            {
                const double u_c_jm1 = 0.5 * (get_u(i_face, ny - 1) + get_u(i_face + 1, ny - 1));
                const double u_c_j   = 0.5 * (get_u(i_face, ny) + get_u(i_face + 1, ny));
                return (hy_ypos_adj * u_c_jm1 + hy * u_c_j) / (hy + hy_ypos_adj);
            }
            return 0.25 * (get_u(i_face, j_face - 1) + get_u(i_face + 1, j_face - 1) + get_u(i_face, j_face) +
                           get_u(i_face + 1, j_face));
        };
        auto calc_jx_face = [&](int i_face, int j_face) -> double {
            const int    j_bound = nearest_phi_row(j_face);
            const double v_on_u  = calc_v_on_u(i_face, j_face);
            double       dphi_dx = 0.0;
            if (i_face == 0 && j_face < 0 && phi_type_map[LocationType::XNegative] == PDEBoundaryType::Neumann)
            {
                // jx_yneg_buffer[0] needs an x-directed phi gradient. On an XNegative
                // Neumann side, use that normal-flux relation directly at this dual-
                // boundary point instead of rebuilding a symmetric phi corner value.
                dphi_dx = m_Bz * v_on_u;
            }
            else if (i_face == 0 && j_face < 0 && phi_type_map[LocationType::XNegative] == PDEBoundaryType::Dirichlet)
            {
                dphi_dx = 2.0 * (phi_aux_yneg(0) - phi_xneg_buffer[0]) / hx;
            }
            else if (i_face == nx && j_face < 0 && phi_type_map[LocationType::XPositive] == PDEBoundaryType::Neumann)
            {
                // Symmetric right-bottom jx corner: still use the x-directed flux
                // relation directly, with v already closed on the two outer auxiliary
                // points.
                dphi_dx = m_Bz * v_on_u;
            }
            else if (i_face == nx && j_face < 0 && phi_type_map[LocationType::XPositive] == PDEBoundaryType::Dirichlet)
            {
                dphi_dx = 2.0 * (phi_xpos_buffer[0] - phi_aux_yneg(nx - 1)) / hx;
            }
            else if (i_face == 0 && phi_type_map[LocationType::XNegative] == PDEBoundaryType::Neumann)
            {
                dphi_dx = phi_xneg_buffer[j_bound];
            }
            else if (i_face == 0 && phi_type_map[LocationType::XNegative] == PDEBoundaryType::Dirichlet)
            {
                dphi_dx = 2.0 * (phi(0, j_bound) - phi_xneg_buffer[j_bound]) / hx;
            }
            else if (i_face == nx && phi_type_map[LocationType::XPositive] == PDEBoundaryType::Neumann)
            {
                dphi_dx = phi_xpos_buffer[j_bound];
            }
            else if (i_face == nx && phi_type_map[LocationType::XPositive] == PDEBoundaryType::Dirichlet)
            {
                dphi_dx = 2.0 * (phi_xpos_buffer[j_bound] - phi(nx - 1, j_bound)) / hx;
            }
            else
            {
                const double dx_face = (i_face == 0 && phi_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented) ?
                                           hx_xneg_seam :
                                           ((i_face == nx && phi_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented) ?
                                                hx_xpos_seam :
                                                hx);
                dphi_dx = (get_phi_aux(i_face, j_face) - get_phi_aux(i_face - 1, j_face)) / dx_face;
            }
            return -dphi_dx + v_on_u * m_Bz;
        };
        auto calc_jy_face = [&](int i_face, int j_face) -> double {
            const int    i_bound = nearest_phi_col(i_face);
            const double u_on_v  = calc_u_on_v(i_face, j_face);
            double       dphi_dy = 0.0;
            if (j_face == 0 && i_face < 0 && phi_type_map[LocationType::YNegative] == PDEBoundaryType::Neumann)
            {
                dphi_dy = -m_Bz * u_on_v;
            }
            else if (j_face == 0 && i_face < 0 && phi_type_map[LocationType::YNegative] == PDEBoundaryType::Dirichlet)
            {
                dphi_dy = 2.0 * (phi_aux_xneg(0) - phi_yneg_buffer[0]) / hy;
            }
            else if (j_face == ny && i_face < 0 && phi_type_map[LocationType::YPositive] == PDEBoundaryType::Neumann)
            {
                dphi_dy = -m_Bz * u_on_v;
            }
            else if (j_face == ny && i_face < 0 && phi_type_map[LocationType::YPositive] == PDEBoundaryType::Dirichlet)
            {
                dphi_dy = 2.0 * (phi_ypos_buffer[0] - phi_aux_xneg(ny - 1)) / hy;
            }
            else if (j_face == 0 && phi_type_map[LocationType::YNegative] == PDEBoundaryType::Neumann)
            {
                dphi_dy = phi_yneg_buffer[i_bound];
            }
            else if (j_face == 0 && phi_type_map[LocationType::YNegative] == PDEBoundaryType::Dirichlet)
            {
                dphi_dy = 2.0 * (phi(i_bound, 0) - phi_yneg_buffer[i_bound]) / hy;
            }
            else if (j_face == ny && phi_type_map[LocationType::YPositive] == PDEBoundaryType::Neumann)
            {
                dphi_dy = phi_ypos_buffer[i_bound];
            }
            else if (j_face == ny && phi_type_map[LocationType::YPositive] == PDEBoundaryType::Dirichlet)
            {
                dphi_dy = 2.0 * (phi_ypos_buffer[i_bound] - phi(i_bound, ny - 1)) / hy;
            }
            else
            {
                const double dy_face = (j_face == 0 && phi_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented) ?
                                           hy_yneg_seam :
                                           ((j_face == ny && phi_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented) ?
                                                hy_ypos_seam :
                                                hy);
                dphi_dy = (get_phi_aux(i_face, j_face) - get_phi_aux(i_face, j_face - 1)) / dy_face;
            }
            return -dphi_dy - u_on_v * m_Bz;
        };

        auto update_jx_xpos_buffer = [&]() {
            if (!m_jxVar->buffer_map.count(domain) || !m_jxVar->buffer_map[domain].count(LocationType::XPositive))
                return;
            double* buf = m_jxVar->buffer_map[domain][LocationType::XPositive];
            if (u_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::XPositive))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::XPositive];
                    field2&          adj_jx     = *m_jxFieldMap[adj_domain];
                    copy_x_to_buffer(buf, adj_jx, 0);
                }
                return;
            }
            for (int j = 0; j < ny; ++j)
                buf[j] = calc_jx_face(nx, j);
        };
        auto update_jx_xneg_buffer = [&]() {
            if (!m_jxVar->buffer_map.count(domain) || !m_jxVar->buffer_map[domain].count(LocationType::XNegative))
                return;
            double* buf = m_jxVar->buffer_map[domain][LocationType::XNegative];
            if (u_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::XNegative))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::XNegative];
                    field2&          adj_jx     = *m_jxFieldMap[adj_domain];
                    const int        adj_nx     = adj_jx.get_nx();
                    copy_x_to_buffer(buf, adj_jx, adj_nx - 1);
                }
                return;
            }
            for (int j = 0; j < ny; ++j)
                buf[j] = calc_jx_face(-1, j);
        };
        auto update_jx_yneg_buffer = [&]() {
            if (!m_jxVar->buffer_map.count(domain) || !m_jxVar->buffer_map[domain].count(LocationType::YNegative))
                return;
            double* buf = m_jxVar->buffer_map[domain][LocationType::YNegative];
            if (u_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::YNegative))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::YNegative];
                    field2&          adj_jx     = *m_jxFieldMap[adj_domain];
                    const int        adj_ny     = adj_jx.get_ny();
                    copy_y_to_buffer(buf, adj_jx, adj_ny - 1);
                }
                return;
            }
            for (int i = 0; i < nx; ++i)
                buf[i] = calc_jx_face(i, -1);
        };
        auto update_jx_ypos_buffer = [&]() {
            if (!m_jxVar->buffer_map.count(domain) || !m_jxVar->buffer_map[domain].count(LocationType::YPositive))
                return;
            double* buf = m_jxVar->buffer_map[domain][LocationType::YPositive];
            if (u_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::YPositive))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::YPositive];
                    field2&          adj_jx     = *m_jxFieldMap[adj_domain];
                    copy_y_to_buffer(buf, adj_jx, 0);
                }
                return;
            }
            for (int i = 0; i < nx; ++i)
                buf[i] = calc_jx_face(i, ny);
        };
        auto update_jy_ypos_buffer = [&]() {
            if (!m_jyVar->buffer_map.count(domain) || !m_jyVar->buffer_map[domain].count(LocationType::YPositive))
                return;
            double* buf = m_jyVar->buffer_map[domain][LocationType::YPositive];
            if (v_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::YPositive))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::YPositive];
                    field2&          adj_jy     = *m_jyFieldMap[adj_domain];
                    copy_y_to_buffer(buf, adj_jy, 0);
                }
                return;
            }
            for (int i = 0; i < nx; ++i)
                buf[i] = calc_jy_face(i, ny);
        };
        auto update_jy_yneg_buffer = [&]() {
            if (!m_jyVar->buffer_map.count(domain) || !m_jyVar->buffer_map[domain].count(LocationType::YNegative))
                return;
            double* buf = m_jyVar->buffer_map[domain][LocationType::YNegative];
            if (v_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::YNegative))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::YNegative];
                    field2&          adj_jy     = *m_jyFieldMap[adj_domain];
                    const int        adj_ny     = adj_jy.get_ny();
                    copy_y_to_buffer(buf, adj_jy, adj_ny - 1);
                }
                return;
            }
            for (int i = 0; i < nx; ++i)
                buf[i] = calc_jy_face(i, -1);
        };
        auto update_jy_xneg_buffer = [&]() {
            if (!m_jyVar->buffer_map.count(domain) || !m_jyVar->buffer_map[domain].count(LocationType::XNegative))
                return;
            double* buf = m_jyVar->buffer_map[domain][LocationType::XNegative];
            if (v_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::XNegative))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::XNegative];
                    field2&          adj_jy     = *m_jyFieldMap[adj_domain];
                    const int        adj_nx     = adj_jy.get_nx();
                    copy_x_to_buffer(buf, adj_jy, adj_nx - 1);
                }
                return;
            }
            for (int j = 0; j < ny; ++j)
                buf[j] = calc_jy_face(-1, j);
        };
        auto update_jy_xpos_buffer = [&]() {
            if (!m_jyVar->buffer_map.count(domain) || !m_jyVar->buffer_map[domain].count(LocationType::XPositive))
                return;
            double* buf = m_jyVar->buffer_map[domain][LocationType::XPositive];
            if (v_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented)
            {
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::XPositive))
                {
                    Domain2DUniform* adj_domain = adj_it->second[LocationType::XPositive];
                    field2&          adj_jy     = *m_jyFieldMap[adj_domain];
                    copy_x_to_buffer(buf, adj_jy, 0);
                }
                return;
            }
            for (int j = 0; j < ny; ++j)
                buf[j] = calc_jy_face(nx, j);
        };

        // ---- jx/jy buffers consumed by applyLorentzForce() ----
        // Current MAC Lorentz interpolation reads:
        //   jx: XPositive, YNegative, xpos_yneg corner;
        //   jy: XNegative, YPositive, xneg_ypos corner.
        // Keep these physically relevant paths together so the closure used by the
        // force term is easy to inspect.
        update_jx_xpos_buffer();
        update_jx_yneg_buffer();
        update_jy_xneg_buffer();
        update_jy_ypos_buffer();

        // ---- compatibility-only jx/jy buffers ----
        // These outer lines are kept populated because Variable2D still exposes the
        // full four-sided buffer layout, but applyLorentzForce() does not currently
        // consume them. Leave them in a separate block so they do not obscure the
        // main MHD closure paths above.
        update_jx_xneg_buffer();
        update_jx_ypos_buffer();
        update_jy_yneg_buffer();
        update_jy_xpos_buffer();

        // Pre-populate physical fallback corners; shared/diagonal corner sync runs
        // in a second pass after every domain's edge buffers are up to date.
        if (u_type_map[LocationType::XPositive] != PDEBoundaryType::Adjacented ||
            u_type_map[LocationType::YNegative] != PDEBoundaryType::Adjacented)
        {
            m_jxVar->xpos_yneg_corner_map[domain] = calc_jx_face(nx, -1);
        }

        if (v_type_map[LocationType::XNegative] != PDEBoundaryType::Adjacented ||
            v_type_map[LocationType::YPositive] != PDEBoundaryType::Adjacented)
        {
            m_jyVar->xneg_ypos_corner_map[domain] = calc_jy_face(-1, ny);
        }

        // ---- jz (center) ghost buffers ----
        // applyLorentzForce() queries jz at i<0 (XNegative) / j<0 (YNegative) when interpolating to faces.
        // These buffers must be populated; otherwise uninitialized reads can produce NaNs.
        if (m_jzVar && m_jzVar->buffer_map.count(domain))
        {
            auto& jz_buf_map = m_jzVar->buffer_map[domain];
            auto  adj_it     = m_adjacency.find(domain);

            // XNegative buffer: jz(-1, j)
            if (jz_buf_map.count(LocationType::XNegative))
            {
                double* buf = jz_buf_map[LocationType::XNegative];
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::XNegative))
                {
                    Domain2DUniform* adj_domain = adj_it->second.at(LocationType::XNegative);
                    field2&          adj_jz     = *m_jzFieldMap[adj_domain];
                    const int        adj_nx     = adj_jz.get_nx();
                    copy_x_to_buffer(buf, adj_jz, adj_nx - 1);
                }
                else
                {
                    // Physical boundary fallback: zero-gradient
                    copy_x_to_buffer(buf, jz, 0);
                }
            }

            // YNegative buffer: jz(i, -1)
            if (jz_buf_map.count(LocationType::YNegative))
            {
                double* buf = jz_buf_map[LocationType::YNegative];
                if (adj_it != m_adjacency.end() && adj_it->second.count(LocationType::YNegative))
                {
                    Domain2DUniform* adj_domain = adj_it->second.at(LocationType::YNegative);
                    field2&          adj_jz     = *m_jzFieldMap[adj_domain];
                    const int        adj_ny     = adj_jz.get_ny();
                    copy_y_to_buffer(buf, adj_jz, adj_ny - 1);
                }
                else
                {
                    // Physical boundary fallback: zero-gradient
                    copy_y_to_buffer(buf, jz, 0);
                }
            }
        }
    }

    // Second pass: synchronize shared/diagonal jx/jy corners now that every
    // domain's edge buffers are freshly populated.
    for (auto& domain : m_domains)
    {
        auto adj_it = m_adjacency.find(domain);
        if (adj_it == m_adjacency.end())
            continue;

        auto& u_type_map = m_uVar->boundary_type_map[domain];
        auto& v_type_map = m_vVar->boundary_type_map[domain];

        if (u_type_map[LocationType::YNegative] == PDEBoundaryType::Adjacented &&
            adj_it->second.count(LocationType::YNegative))
        {
            Domain2DUniform* adj_domain = adj_it->second[LocationType::YNegative];
            auto             adj_buf_it = m_jxVar->buffer_map.find(adj_domain);
            if (adj_buf_it != m_jxVar->buffer_map.end() && adj_buf_it->second.count(LocationType::XPositive))
            {
                double* adj_xpos                      = adj_buf_it->second[LocationType::XPositive];
                int     adj_ny                        = adj_domain->get_ny();
                m_jxVar->xpos_yneg_corner_map[domain] = adj_xpos[adj_ny - 1];
            }
        }
        if (u_type_map[LocationType::XPositive] == PDEBoundaryType::Adjacented &&
            adj_it->second.count(LocationType::XPositive))
        {
            Domain2DUniform* adj_domain = adj_it->second[LocationType::XPositive];
            auto&            adj_types  = m_uVar->boundary_type_map[adj_domain];
            if (adj_types[LocationType::YNegative] == PDEBoundaryType::Adjacented && m_adjacency.count(adj_domain) &&
                m_adjacency.at(adj_domain).count(LocationType::YNegative))
            {
                Domain2DUniform* diag_domain          = m_adjacency.at(adj_domain).at(LocationType::YNegative);
                field2&          diag_jx              = *m_jxFieldMap[diag_domain];
                m_jxVar->xpos_yneg_corner_map[domain] = diag_jx(0, diag_domain->get_ny() - 1);
            }
            else if (u_type_map[LocationType::YNegative] != PDEBoundaryType::Adjacented)
            {
                auto adj_buf_it = m_jxVar->buffer_map.find(adj_domain);
                if (adj_buf_it != m_jxVar->buffer_map.end() && adj_buf_it->second.count(LocationType::YNegative))
                    m_jxVar->xpos_yneg_corner_map[domain] = adj_buf_it->second[LocationType::YNegative][0];
            }
        }

        if (v_type_map[LocationType::XNegative] == PDEBoundaryType::Adjacented &&
            adj_it->second.count(LocationType::XNegative))
        {
            Domain2DUniform* adj_domain = adj_it->second[LocationType::XNegative];
            auto             adj_buf_it = m_jyVar->buffer_map.find(adj_domain);
            if (adj_buf_it != m_jyVar->buffer_map.end() && adj_buf_it->second.count(LocationType::YPositive))
            {
                double* adj_ypos                      = adj_buf_it->second[LocationType::YPositive];
                int     adj_nx                        = adj_domain->get_nx();
                m_jyVar->xneg_ypos_corner_map[domain] = adj_ypos[adj_nx - 1];
            }
        }
        if (v_type_map[LocationType::YPositive] == PDEBoundaryType::Adjacented &&
            adj_it->second.count(LocationType::YPositive))
        {
            Domain2DUniform* adj_domain = adj_it->second[LocationType::YPositive];
            auto&            adj_types  = m_vVar->boundary_type_map[adj_domain];
            if (adj_types[LocationType::XNegative] == PDEBoundaryType::Adjacented && m_adjacency.count(adj_domain) &&
                m_adjacency.at(adj_domain).count(LocationType::XNegative))
            {
                Domain2DUniform* diag_domain          = m_adjacency.at(adj_domain).at(LocationType::XNegative);
                field2&          diag_jy              = *m_jyFieldMap[diag_domain];
                m_jyVar->xneg_ypos_corner_map[domain] = diag_jy(diag_domain->get_nx() - 1, 0);
            }
            else if (v_type_map[LocationType::XNegative] != PDEBoundaryType::Adjacented)
            {
                auto adj_buf_it = m_jyVar->buffer_map.find(adj_domain);
                if (adj_buf_it != m_jyVar->buffer_map.end() && adj_buf_it->second.count(LocationType::XNegative))
                    m_jyVar->xneg_ypos_corner_map[domain] = adj_buf_it->second[LocationType::XNegative][0];
            }
        }
    }
}

void MHDModule2D::phys_boundary_update_phi()
{
    if (!m_initialized)
        throw std::runtime_error("MHDModule2D::phys_boundary_update_phi(): module not initialized");

    for (auto& domain : m_domains)
    {
        field2& u   = *m_uFieldMap[domain];
        field2& v   = *m_vFieldMap[domain];
        field2& phi = *m_phiFieldMap[domain];

        const int nx = domain->get_nx();
        const int ny = domain->get_ny();

        auto& type_map   = m_phiVar->boundary_type_map[domain];
        auto& has_map    = m_phiVar->has_boundary_value_map[domain];
        auto& val_map    = m_phiVar->boundary_value_map[domain];
        auto& buffer_map = m_phiVar->buffer_map[domain];

        double* u_xneg_buffer    = m_uVar->buffer_map[domain][LocationType::XNegative];
        double* u_xpos_buffer    = m_uVar->buffer_map[domain][LocationType::XPositive];
        double* u_yneg_buffer    = m_uVar->buffer_map[domain][LocationType::YNegative];
        double* u_ypos_buffer    = m_uVar->buffer_map[domain][LocationType::YPositive];
        double* v_xneg_buffer    = m_vVar->buffer_map[domain][LocationType::XNegative];
        double* v_xpos_buffer    = m_vVar->buffer_map[domain][LocationType::XPositive];
        double* v_yneg_buffer    = m_vVar->buffer_map[domain][LocationType::YNegative];
        double* v_ypos_buffer    = m_vVar->buffer_map[domain][LocationType::YPositive];
        double       xpos_yneg_corner = m_uVar->xpos_yneg_corner_map[domain];
        double       xneg_ypos_corner = m_vVar->xneg_ypos_corner_map[domain];
        const double u_xpos_ypos_corner =
            resolve_u_xpos_ypos_corner(domain, m_uVar, m_adjacency, m_uFieldMap, m_uVar->buffer_map);
        const double v_xpos_ypos_corner =
            resolve_v_xpos_ypos_corner(domain, m_vVar, m_adjacency, m_vFieldMap, m_vVar->buffer_map);

        auto get_u = [&](int i_idx, int j_idx) -> double {
            if (i_idx == nx && j_idx == ny)
                return u_xpos_ypos_corner;
            return get_u_with_boundary(
                i_idx, j_idx, nx, ny, u, u_xneg_buffer, u_xpos_buffer, u_yneg_buffer, u_ypos_buffer, xpos_yneg_corner);
        };
        auto get_v = [&](int i_idx, int j_idx) -> double {
            if (i_idx == nx && j_idx == ny)
                return v_xpos_ypos_corner;
            return get_v_with_boundary(
                i_idx, j_idx, nx, ny, v, v_xneg_buffer, v_xpos_buffer, v_yneg_buffer, v_ypos_buffer, xneg_ypos_corner);
        };
        auto get_bound_val = [&](LocationType loc, int idx) -> double {
            auto has_it = has_map.find(loc);
            auto val_it = val_map.find(loc);
            if (has_it != has_map.end() && has_it->second && val_it != val_map.end() && val_it->second != nullptr)
            {
                return val_it->second[idx];
            }
            return 0.0;
        };

        for (auto& [loc, type] : type_map)
        {
            if (type == PDEBoundaryType::Adjacented || !buffer_map.count(loc))
                continue;

            switch (loc)
            {
                case LocationType::XNegative:
                    if (type == PDEBoundaryType::Dirichlet)
                    {
                        for (int j = 0; j < ny; ++j)
                            buffer_map[loc][j] = get_bound_val(loc, j);
                    }
                    else if (type == PDEBoundaryType::Neumann)
                    {
                        for (int j = 0; j < ny; ++j)
                        {
                            const double v_on_u =
                                0.25 * (get_v(-1, j) + get_v(0, j) + get_v(-1, j + 1) + get_v(0, j + 1));
                            buffer_map[loc][j] = v_on_u * m_Bz;
                        }
                    }
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(buffer_map[loc], phi, nx - 1);
                    else
                        copy_x_to_buffer(buffer_map[loc], phi, 0);
                    break;
                case LocationType::XPositive:
                    if (type == PDEBoundaryType::Dirichlet)
                    {
                        for (int j = 0; j < ny; ++j)
                            buffer_map[loc][j] = get_bound_val(loc, j);
                    }
                    else if (type == PDEBoundaryType::Neumann)
                    {
                        for (int j = 0; j < ny; ++j)
                        {
                            const double v_on_u =
                                0.25 * (get_v(nx - 1, j) + get_v(nx, j) + get_v(nx - 1, j + 1) + get_v(nx, j + 1));
                            buffer_map[loc][j] = v_on_u * m_Bz;
                        }
                    }
                    else if (type == PDEBoundaryType::Periodic)
                        copy_x_to_buffer(buffer_map[loc], phi, 0);
                    else
                        copy_x_to_buffer(buffer_map[loc], phi, nx - 1);
                    break;
                case LocationType::YNegative:
                    if (type == PDEBoundaryType::Dirichlet)
                    {
                        for (int i = 0; i < nx; ++i)
                            buffer_map[loc][i] = get_bound_val(loc, i);
                    }
                    else if (type == PDEBoundaryType::Neumann)
                    {
                        for (int i = 0; i < nx; ++i)
                        {
                            const double u_on_v =
                                0.25 * (get_u(i, -1) + get_u(i + 1, -1) + get_u(i, 0) + get_u(i + 1, 0));
                            buffer_map[loc][i] = -u_on_v * m_Bz;
                        }
                    }
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(buffer_map[loc], phi, ny - 1);
                    else
                        copy_y_to_buffer(buffer_map[loc], phi, 0);
                    break;
                case LocationType::YPositive:
                    if (type == PDEBoundaryType::Dirichlet)
                    {
                        for (int i = 0; i < nx; ++i)
                            buffer_map[loc][i] = get_bound_val(loc, i);
                    }
                    else if (type == PDEBoundaryType::Neumann)
                    {
                        for (int i = 0; i < nx; ++i)
                        {
                            const double u_on_v =
                                0.25 * (get_u(i, ny - 1) + get_u(i + 1, ny - 1) + get_u(i, ny) + get_u(i + 1, ny));
                            buffer_map[loc][i] = -u_on_v * m_Bz;
                        }
                    }
                    else if (type == PDEBoundaryType::Periodic)
                        copy_y_to_buffer(buffer_map[loc], phi, 0);
                    else
                        copy_y_to_buffer(buffer_map[loc], phi, ny - 1);
                    break;
                default:
                    throw std::runtime_error("MHDModule2D::phys_boundary_update_phi(): invalid location type");
            }
        }
    }
}

void MHDModule2D::buffer_update_phi()
{
    if (!m_initialized)
        throw std::runtime_error("MHDModule2D::buffer_update_phi(): module not initialized");

    for (auto& domain : m_domains)
    {
        auto& type_map   = m_phiVar->boundary_type_map[domain];
        auto& buffer_map = m_phiVar->buffer_map[domain];
        auto  adj_dom_it = m_adjacency.find(domain);

        for (auto& [loc, type] : type_map)
        {
            if (type != PDEBoundaryType::Adjacented || !buffer_map.count(loc) || adj_dom_it == m_adjacency.end() ||
                !adj_dom_it->second.count(loc))
            {
                continue;
            }

            Domain2DUniform* adj_domain = adj_dom_it->second[loc];
            field2&          adj_phi    = *m_phiFieldMap[adj_domain];
            const int        adj_nx     = adj_phi.get_nx();
            const int        adj_ny     = adj_phi.get_ny();

            switch (loc)
            {
                case LocationType::XNegative:
                    copy_x_to_buffer(buffer_map[loc], adj_phi, adj_nx - 1);
                    break;
                case LocationType::XPositive:
                    copy_x_to_buffer(buffer_map[loc], adj_phi, 0);
                    break;
                case LocationType::YNegative:
                    copy_y_to_buffer(buffer_map[loc], adj_phi, adj_ny - 1);
                    break;
                case LocationType::YPositive:
                    copy_y_to_buffer(buffer_map[loc], adj_phi, 0);
                    break;
                default:
                    throw std::runtime_error("MHDModule2D::buffer_update_phi(): invalid location type");
            }
        }
    }
}
