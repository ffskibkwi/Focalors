#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

// Forward Euler / centered 2D diffusion requires D*dt*(hx^-2+hy^-2) <= 1/2.
// Use the existing FE margin (0.20*h^2/D on a square grid). This is a
// diffusion restriction; the case's convection and MHD restrictions still apply.
inline double scalar_diffusion_dt_limit_2d(double hx, double hy, double diffusivity)
{
    if (diffusivity == 0.0)
        return std::numeric_limits<double>::infinity();
    if (!(hx > 0.0 && hy > 0.0 && diffusivity > 0.0) || !std::isfinite(hx) || !std::isfinite(hy) ||
        !std::isfinite(diffusivity))
        throw std::invalid_argument("Scalar diffusion time step requires positive finite spacing and diffusivity.");
    return 0.40 / (diffusivity * (1.0 / (hx * hx) + 1.0 / (hy * hy)));
}
