#pragma once

#include "ns_solver2d.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace nonnewton_output_detail
{
    // The time integrator owns relaxed mu and cached stresses. Temporarily
    // reconstruct output fields, then restore every value touched by that work.
    // In particular, output frequency must not advance viscosity relaxation.
    class RestoreDerivedFields
    {
        struct FieldBackup
        {
            field2*             field;
            std::vector<double> values;
        };
        struct BufferBackup
        {
            double*             buffer;
            std::vector<double> values;
        };
        std::vector<FieldBackup>  fields;
        std::vector<BufferBackup> buffers;

        void save_fields(Variable2D& variable)
        {
            for (const auto& [domain, field] : variable.field_map)
                fields.push_back({field, std::vector<double>(field->value, field->value + field->get_size_n())});
        }

    public:
        RestoreDerivedFields(ConcatNSSolver2D& solver, Variable2D* phi)
        {
            for (auto* variable : {solver.mu_var, solver.tau_xx_var, solver.tau_yy_var, solver.tau_xy_var})
                save_fields(*variable);
            if (phi)
            {
                save_fields(*phi);
                for (const auto& [domain, location_buffers] : phi->buffer_map)
                    for (const auto& [location, buffer] : location_buffers)
                    {
                        const int n = (location == LocationType::XNegative || location == LocationType::XPositive) ?
                                          domain->get_ny() :
                                          domain->get_nx();
                        buffers.push_back({buffer, std::vector<double>(buffer, buffer + n)});
                    }
            }
        }

        RestoreDerivedFields(const RestoreDerivedFields&)            = delete;
        RestoreDerivedFields& operator=(const RestoreDerivedFields&) = delete;

        ~RestoreDerivedFields()
        {
            for (const auto& saved : fields)
                std::copy(saved.values.begin(), saved.values.end(), saved.field->value);
            for (const auto& saved : buffers)
                std::copy(saved.values.begin(), saved.values.end(), saved.buffer);
        }
    };
} // namespace nonnewton_output_detail

// Call after synchronizing velocity boundaries. Inside output(), mu/tau are the
// instantaneous constitutive values of the current u/v, even when the integrator
// uses alpha < 1. Passing phi also refreshes its current-velocity solution.
// No velocity, pressure, SFD state, or multistep history is advanced.
template<typename Output>
auto with_current_derived_fields(ConcatNSSolver2D& solver, Variable2D* phi, Output&& output) -> decltype(output())
{
    nonnewton_output_detail::RestoreDerivedFields restore(solver, phi);
    solver.viscosity_update(false);
    solver.mu_shared_boundary_field_update();
    solver.stress_update();
    solver.tau_xy_shared_boundary_field_update();
    if (phi)
        solver.refresh_electric_potential_for_output();
    return output();
}
