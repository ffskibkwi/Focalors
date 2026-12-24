"""Regress the actual four CLI paths that used to finish with |c| ~ 1e18."""
import argparse
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binary-dir', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OMP_PROC_BIND='spread', OMP_PLACES='cores')
    common = ['h=0.0625', 'lx_1=2', 'lx_3=2', 'ly_4=2', 'ly_5=2',
              'Re=100', 'Ha=10', 'model_type=2', 'n_index=0.3568', 'gamma_ref=100',
              'mu_ref=0.00596', 'Sc=0.001', 'dt_factor=0.016', 'T_total=0.02',
              'steady_stop_enabled=0', 'perturb_eps=0', 'pv_output_step=1000000',
              'history_output_step=1000000', 'postprocess_output_step=1000000', 'gmres_tol=1e-12']
    for suffix in ['', '_stability', '_stability_gci', '_quarter_symmetric']:
        executable = args.binary_dir/('benchmark_2d_cross_shaped_channel_mhd_nonnewton_mac'+suffix)
        with tempfile.TemporaryDirectory(prefix='scalar-step-', dir=args.output_root) as temporary:
            run = Path(temporary)
            extra = [] if suffix == '_quarter_symmetric' else ['startup_dt_factor=0.0005', 'startup_t_end=0.003']
            result = subprocess.run([str(executable), *common, *extra, 'root_dir='+str(run)],
                                    env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=45)
            assert result.returncode == 0, result.stdout
            params = dict(re.findall(r'^\s*(\w+)\s*=\s*([^;\n]+)', (run/'paras_record.m').read_text(), re.M))
            dt = float(params['dt_base'])
            diffusion = 1.0/(100.0*0.001)
            fourier_sum = diffusion*dt*2/(0.0625**2)
            assert 0.0 < fourier_sum <= 0.5, (suffix, dt, fourier_sum)
            assert abs(float(params['final_time'])-0.02) < 1e-12, params
            files = list((run/'final').glob('c_*.csv'))
            assert len(files) == (3 if suffix == '_quarter_symmetric' else 5), files
            low, high = math.inf, -math.inf
            for path in files:
                with path.open() as stream:
                    for row in csv.reader(stream):
                        for cell in row:
                            value = float(cell)
                            assert math.isfinite(value), (path, value)
                            low, high = min(low, value), max(high, value)
            assert low >= -1e-8 and high <= 1+1e-8, (suffix, low, high)
            print(executable.name, 'dt=', dt, 'Fourier sum=', fourier_sum, 'range=', (low, high))


if __name__ == '__main__':
    main()
