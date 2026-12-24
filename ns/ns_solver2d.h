#pragma once

#include "base/pch.h"

#include "mhd_module_2d_mac.h"
#include "pe/concat/concat_solver2d.h"
#include "sfd_module_2d.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

enum class TimeScheme2D
{
    FE,
    AB2,
    AB3_AB2
};

TimeScheme2D parse_time_scheme_2d(const std::string& scheme_name);
std::string  time_scheme_2d_name(TimeScheme2D scheme);

struct FlowStabilityNumbers
{
    double max_cfl = 0.0;
    double max_fo  = 0.0;
    double max_u   = 0.0;
    double max_v   = 0.0;
    double max_mu  = 0.0;
};

class ConcatNSSolver2D
{
    // Simple: Only for single main domain geometry
public:
    Variable2D *           u_var = nullptr, *v_var = nullptr, *p_var = nullptr;
    ConcatPoissonSolver2D* p_solver = nullptr;

    // Non-Newtonian fields
    Variable2D *mu_var = nullptr, *tau_xx_var = nullptr, *tau_yy_var = nullptr, *tau_xy_var = nullptr;

    ConcatNSSolver2D(Variable2D*            in_u_var,
                     Variable2D*            in_v_var,
                     Variable2D*            in_p_var,
                     ConcatPoissonSolver2D* in_p_solver);

    // void init();
    void variable_check();
    void init_mhd(Variable2D* in_phi_var = nullptr);
    void init_sfd(const SFDConfig& cfg);
    void disable_sfd();
    bool is_sfd_enabled() const;
    void reset_sfd_filter();
    void sync_sfd_filter_to_current();
    bool write_sfd_filter_csv(const std::string& dir, const std::string& step_tag) const;
    bool read_sfd_filter_csv(const std::string& dir, const std::string& step_tag);
    SFDMetrics get_last_sfd_metrics() const;
    void setTimeStep(double in_dt);
    void set_time_scheme(TimeScheme2D scheme);
    TimeScheme2D get_time_scheme() const { return time_scheme; }
    void set_incremental_pressure(bool enable);
    bool is_incremental_pressure() const { return incremental_pressure; }
    void reset_time_history();
    void zero_physical_pressure();
    void init_physical_pressure_from_p_var(double scale = 1.0);
    FlowStabilityNumbers compute_cfl_fo_numbers() const;
    void solve();
    void normalize_pressure();

    // Non-Newtonian methods
    void init_nonnewton(Variable2D* in_mu_var,
                        Variable2D* in_tau_xx_var,
                        Variable2D* in_tau_yy_var,
                        Variable2D* in_tau_xy_var,
                        Variable2D* in_phi_var = nullptr);
    void solve_nonnewton();
    // Output reconstruction may bypass numerical under-relaxation without changing its configured value.
    void viscosity_update(bool apply_relaxation = true);
    void refresh_electric_potential_for_output();
    void mu_shared_boundary_field_update();
    void tau_xy_shared_boundary_field_update();
    void stress_update();
    void stress_buffer_update();
    void euler_conv_diff_inner_nonnewton();
    void euler_conv_diff_outer_nonnewton();

    /**
     * Physics boundary update.
     *
     * Step 1 of PISO.
     *
     * Iterate through each boundary that may require updating,
     * and determine whether updating is needed based on the connection conditions.
     *
     * If a boundary should be update, the updating strategy is:
     * A field-related row (or column) is denoted as fb, and a physical boundary is denoted as pb.
     * (1) When fb coincides with pb, compute fb based on the pb type and pb value.
     * (2) When fb and its corresponding buffer are symmetric with respect to pb, compute the buffer based on the pb
     * type, pb value, and fb.
     * For the first case, if the boundary condition is of Dirichlet type,
     * the assignment only needs to be done once, without repeating it in each iteration of the solution loop.
     * However, if the boundary condition is of Neumann type,
     * it will depend on the adjacent row/column near the boundary,
     * which in turn requires the solution of the Navier–Stokes equations.
     * Therefore, this type of boundary needs to be updated in every iteration of the solution loop.
     * For simplicity in programming, we will not distinguish
     * whether a boundary needs to be assigned only once or in every iteration,
     * since the computational cost of the boundary handling function is already very small.
     */
    void phys_boundary_update();
    /**
     * Non-diagonal shared boundary update.
     *
     * Step 2 of PISO.
     *
     * Iterate through each boundary that may require updating,
     * and determine whether updating is needed based on the connection conditions.
     *
     * If a boundary should be update, the updating strategy is:
     *
     * When a local buffer or corner has a physically coincident position pos in a non-diagonal neighboring field
     * (denoted as fn), assign fn(pos) to the local buffer or corner.
     */
    void nondiag_shared_boundary_update();

    /**
     * Diagonal shared boundary update.
     *
     * Step 3 of PISO.
     *
     * Iterate through each boundary that may require updating,
     * and determine whether updating is needed based on the connection conditions.
     *
     * YPositivedating strategy is similar to nondiag_shared_boundary_update.
     *
     * The importance of diagonal shared boundary updating:
     * When performing NS calculations on shared boundary, if the calculation point is an endpoint of a column or row,
     * then certain buffer values ​​need to be taken.
     * Among these buffer dependencies, one buffer is special because it:
     * (1) When a diagonal domain exists, it originates from the diagonal domain.
     * (2) When a diagonal domain does not exist, it originates from the directly adjacent domain.
     *
     * This step is needed by the predictor's outer convection-diffusion stencil,
     * but not by the div(u*)/pressure-gradient path, which only reads orthogonal buffers.
     *
     * In some cases, the domain might not use the updated buffer/corner at this step, but that's okay.
     * To avoid programming complexity, we won't determine whether to update based on whether it will be used.
     * We'll simply determine it based on the connection conditions.
     */
    void diag_shared_boundary_update();

    /**
     * Euler convection and diffusion term inner calculation.
     *
     * Step 4 of PISO.
     *
     * It is independent of the buffer/corner.
     */
    void euler_conv_diff_inner();

    /**
     * Euler convection and diffusion term outer calculation.
     *
     * Step 5 of PISO.
     *
     * It is dependent of the buffer/corner.
     */
    void euler_conv_diff_outer();

    void velocity_div_inner();
    void velocity_div_outer();
    void pressure_buffer_update();
    void add_pressure_gradient();

    /**
     * Compute raw MAC vorticity without first interpolating velocity to cell centers.
     *
     * The result is stored on the domain's lower-left node stencil with the same
     * array shape as a center field (nx by ny):
     *   omega(i,j) = [v(i,j)-v(i-1,j)]/hx - [u(i,j)-u(i,j-1)]/hy.
     * Boundary values are taken from the synchronized x-negative and y-negative
     * velocity buffers. The output variable must share the same geometry and use
     * center-sized fields on each domain.
     */
    void raw_vorticity_update(Variable2D& vorticity_var) const;
    static void raw_vorticity_update(const Variable2D& u_var,
                                     const Variable2D& v_var,
                                     Variable2D&       vorticity_var);

private:
    void apply_sfd_if_enabled();
    void neumann_corner_closure_update();
    void stress_update_boundary_strip();
    void ensure_multistep_storage();
    void ensure_p_phys_storage();
    void update_p_phys_mid_buffers();
    void subtract_physical_pressure_gradient(double scale_dt);
    void run_incremental_pressure_projection(bool extrapolate_to_end);
    void compute_multistep_weights(double& c0, double& c1, double& c2, double& d0, double& d1) const;
    void multistep_conv_diff_newtonian(double c0, double c1, double c2, double d0, double d1, bool use_mhd);
    void multistep_conv_diff_nonnewton(double c0,
                                       double c1,
                                       double c2,
                                       double d0,
                                       double d1,
                                       bool   use_mhd_general,
                                       bool   use_bz0_mhd);

protected:
    std::vector<Domain2DUniform*>                                                            domains;
    std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>> adjacency;

    std::unordered_map<Domain2DUniform*, field2*> u_field_map, v_field_map, p_field_map;
    std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>> u_buffer_map, v_buffer_map,
        p_buffer_map;
    std::unordered_map<Domain2DUniform*, field2*> u_temp_field_map, v_temp_field_map;

    // Non-Newtonian field maps
    std::unordered_map<Domain2DUniform*, field2*> mu_field_map;
    std::unordered_map<Domain2DUniform*, field2*> tau_xx_field_map;
    std::unordered_map<Domain2DUniform*, field2*> tau_yy_field_map;
    std::unordered_map<Domain2DUniform*, field2*> tau_xy_field_map;

    std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>> tau_xx_buffer_map,
        tau_yy_buffer_map;

    std::unordered_map<Domain2DUniform*, double>& xneg_ypos_corner_map;
    std::unordered_map<Domain2DUniform*, double>& xpos_yneg_corner_map;

    std::unique_ptr<MHDModule2D> mhd_module;
    std::unique_ptr<SFDModule2D> sfd_module;

    // Multi-step time integration and incremental pressure correction state (lazily allocated)
    TimeScheme2D time_scheme          = TimeScheme2D::FE;
    bool         incremental_pressure = false;
    int          time_history_count   = 0;
    int          conv_slot_p1         = 0;
    double       dt_prev1             = 0.0;
    double       dt_prev2             = 0.0;
    bool         has_p_phys_mid_prev  = false;
    double       p_mid_dt_prev        = 0.0;

    // Row-packed SoA history per domain: row i occupies [3*ny] doubles:
    //   [0..ny-1] = conv slot 0, [ny..2*ny-1] = conv slot 1, [2*ny..3*ny-1] = diff_prev1.
    // Keeps all 3 history rows adjacent in L1/TLB while preserving unit stride for SIMD.
    std::unordered_map<Domain2DUniform*, std::vector<double>>     hist_u_map, hist_v_map;
    std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>>       p_phys_mid_map;
    std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, std::vector<double>>> p_phys_mid_buffer_map;
    std::unordered_map<Domain2DUniform*, std::unique_ptr<field2>> p_step_delta_map;

    double dt;
    int    num_it;
    int    corr_it;
    double nu;
};
