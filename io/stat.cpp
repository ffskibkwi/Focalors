#include "stat.h"

#include <cmath>

double calc_rms(Variable2D& var)
{
    bool   uniform_cell_area = true;
    double ref_area          = 0.0;
    bool   has_ref_area      = false;
    for (auto kv : var.field_map)
    {
        const double area = kv.first->get_hx() * kv.first->get_hy();
        if (!has_ref_area)
        {
            ref_area     = area;
            has_ref_area = true;
        }
        else if (area != ref_area)
        {
            uniform_cell_area = false;
            break;
        }
    }

    if (uniform_cell_area)
    {
        double sum = 0.0;
        for (auto kv : var.field_map)
            sum += kv.second->squared_sum();

        unsigned long long mesh_num = 0;
        for (auto kv : var.field_map)
            mesh_num += kv.second->get_size_n();

        return std::sqrt(sum / mesh_num);
    }

    double weighted_sum = 0.0;
    double total_area   = 0.0;
    for (auto kv : var.field_map)
    {
        const double cell_area = kv.first->get_hx() * kv.first->get_hy();
        weighted_sum += kv.second->squared_sum() * cell_area;
        total_area += static_cast<double>(kv.second->get_size_n()) * cell_area;
    }

    return std::sqrt(weighted_sum / total_area);
}

double calc_rms(Variable3D& var)
{
    bool   uniform_cell_vol = true;
    double ref_vol          = 0.0;
    bool   has_ref_vol      = false;
    for (auto kv : var.field_map)
    {
        const double vol = kv.first->get_hx() * kv.first->get_hy() * kv.first->get_hz();
        if (!has_ref_vol)
        {
            ref_vol     = vol;
            has_ref_vol = true;
        }
        else if (vol != ref_vol)
        {
            uniform_cell_vol = false;
            break;
        }
    }

    if (uniform_cell_vol)
    {
        double sum = 0.0;
        for (auto kv : var.field_map)
            sum += kv.second->squared_sum();

        unsigned long long mesh_num = 0;
        for (auto kv : var.field_map)
            mesh_num += kv.second->get_size_n();

        return std::sqrt(sum / mesh_num);
    }

    double weighted_sum = 0.0;
    double total_vol    = 0.0;
    for (auto kv : var.field_map)
    {
        const double cell_vol = kv.first->get_hx() * kv.first->get_hy() * kv.first->get_hz();
        weighted_sum += kv.second->squared_sum() * cell_vol;
        total_vol += static_cast<double>(kv.second->get_size_n()) * cell_vol;
    }

    return std::sqrt(weighted_sum / total_vol);
}