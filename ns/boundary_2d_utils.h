#pragma once

#include "base/domain/domain2d.h"
#include "base/domain/variable2d.h"
#include "base/field/field2.h"
#include "base/field/field3.h"
#include "base/location_boundary.h"

#include <unordered_map>
#include <vector>

void assign_x(field2& f, int dest, double* val_ptr, double val_default);
void assign_y(field2& f, int dest, double* val_ptr, double val_default);

void copy_x(field2& f, int src, int dest);
void copy_y(field2& f, int src, int dest);

void mirror_x(field2& f, int src, int dest, double* val_ptr, double val_default);
void mirror_y(field2& f, int src, int dest, double* val_ptr, double val_default);

void assign_val_to_buffer(double* buffer, int length, double* val_ptr, double val_default);

void copy_x_to_buffer(double* buffer, field2& f, int src);
void copy_y_to_buffer(double* buffer, field2& f, int src);

// buffer(dest, j) = f(src, j)
void copy_src_x_to_buffer_x(field2& buffer, field2& f, int src, int dest);

// buffer(i, dest) = f(i, src);
void copy_src_y_to_buffer_y(field2& buffer, field2& f, int src, int dest);

// buffer(j, dest) = f(src, j);
void copy_src_x_to_buffer_y(field2& buffer, field2& f, int src, int dest);

// buffer(dest, i) = f(i, src);
void copy_src_y_to_buffer_x(field2& buffer, field2& f, int src, int dest);

void mirror_x_to_buffer(double* buffer, field2& f, int src, double* val_ptr, double val_default);
void mirror_y_to_buffer(double* buffer, field2& f, int src, double* val_ptr, double val_default);

void neumann_x_to_buffer(double* buffer, field2& f, int src, double* q_ptr, double q_default, double hx, double sign);
void neumann_y_to_buffer(double* buffer, field2& f, int src, double* q_ptr, double q_default, double hy, double sign);
// Swap underlying data pointers of two same-typed fields (no shape/metadata change)
void swap_field_data(field2& a, field2& b);

// Check whether all physical boundaries of a variable are Neumann.
// Return true iff all non-Adjacented boundaries are Neumann or Periodic.
bool isAllNeumannBoundary(const Variable2D& var);

// Subtract global mean of (RHS + Neumann boundary contributions) for pure Neumann Poisson problems.
// Return the subtracted mean value.
double normalizeRhsForNeumannBc(const Variable2D&                                    var,
                                const std::vector<Domain2DUniform*>&                 domains,
                                const std::unordered_map<Domain2DUniform*, field2*>& fieldMap);

inline double get_u_with_boundary(int           i,
                                  int           j,
                                  int           nx,
                                  int           ny,
                                  const field2& u,
                                  double*       u_xneg_buffer,
                                  double*       u_xpos_buffer,
                                  double*       u_yneg_buffer,
                                  double*       u_ypos_buffer,
                                  double        xpos_yneg_corner)
{
    if (i >= 0 && i < nx && j >= 0 && j < ny)
        return u(i, j);
    if (j < 0)
        return (i >= nx) ? xpos_yneg_corner : u_yneg_buffer[i];
    if (j >= ny)
        return u_ypos_buffer[i];
    if (i >= nx)
        return u_xpos_buffer[j];
    // i < 0
    return u_xneg_buffer[j];
}

inline double get_v_with_boundary(int           i,
                                  int           j,
                                  int           nx,
                                  int           ny,
                                  const field2& v,
                                  double*       v_xneg_buffer,
                                  double*       v_xpos_buffer,
                                  double*       v_yneg_buffer,
                                  double*       v_ypos_buffer,
                                  double        xneg_ypos_corner)
{
    if (i >= 0 && i < nx && j >= 0 && j < ny)
        return v(i, j);
    if (i < 0)
        return (j >= ny) ? xneg_ypos_corner : v_xneg_buffer[j];
    if (i >= nx)
        return v_xpos_buffer[j];
    if (j >= ny)
        return v_ypos_buffer[i];
    // j < 0
    return v_yneg_buffer[i];
}

// Safely resolve u(nx, ny) at physical location (x0 + nx*hx, y0 + (ny + 0.5)*hy)
// without reading past the length-nx u_ypos_buffer.
double resolve_u_xpos_ypos_corner(
    Domain2DUniform*                                                                               domain,
    const Variable2D*                                                                              u_var,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>>& adjacency,
    const std::unordered_map<Domain2DUniform*, field2*>&                                           u_field_map,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>>&         u_buffer_map);

// Safely resolve v(nx, ny) at physical location (x0 + (nx + 0.5)*hx, y0 + ny*hy)
// without reading past the length-ny v_xpos_buffer.
double resolve_v_xpos_ypos_corner(
    Domain2DUniform*                                                                               domain,
    const Variable2D*                                                                              v_var,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, Domain2DUniform*>>& adjacency,
    const std::unordered_map<Domain2DUniform*, field2*>&                                           v_field_map,
    const std::unordered_map<Domain2DUniform*, std::unordered_map<LocationType, double*>>&         v_buffer_map);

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
                                double          up_bc_default);
