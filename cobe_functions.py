## Lab 4
from netCDF4 import Dataset
import numpy as np
def read_latest_sst(nc_file):
    """
    Reads the most recent SST map from a file and returns it as a 2D array.

    Parameters
    ----------
    filename : str
        Path to the SST data file (e.g., NetCDF).

    Returns
    -------
    numpy.ndarray
        2D array containing the most recent SST map.
    """
    with Dataset(nc_file, mode = 'r') as ds:
        sst = ds.variables['sst']
        latest_sst = sst[-1,:,:]
        return latest_sst.filled(np.nan) if hasattr(latest_sst, 'filled') else latest_sst

## Lab 5
from netCDF4 import Dataset
import numpy as np
import matplotlib.pyplot as plt

def read_sst_timeseries(nc_file, latitude, longitude):
    """
    Reads the SST time series at a specified latitude and longitude.
    """
    with Dataset(nc_file, mode='r') as ds:
        sst = ds.variables['sst'][:]         # shape: (time, lat, lon)
        lats = ds.variables['lat'][:]
        lons = ds.variables['lon'][:]
        time = ds.variables['time'][:] if 'time' in ds.variables else np.arange(sst.shape[0])

        # Find nearest grid cell
        lat_idx = np.argmin(np.abs(lats - latitude))
        lon_idx = np.argmin(np.abs(lons - longitude))

        # Extract SST time series
        sst_series = sst[:, lat_idx, lon_idx]

        # Handle masked arrays
        if hasattr(sst_series, 'filled'):
            sst_series = sst_series.filled(np.nan)

        return sst_series, time

from netCDF4 import Dataset, num2date
import datetime

def load_time(nc_file):
    """
    Loads the time vector from the SST dataset and converts it
    to standard Python datetime objects (plot-friendly).
    """
    with Dataset(nc_file, mode='r') as ds:
        time_var = ds.variables['time']
        time_datetimes = num2date(
            time_var[:],
            units=time_var.units,
            calendar=getattr(time_var, 'calendar', 'standard')
        )

        # Convert cftime objects to native Python datetimes
        # Matplotlib cannot plot cftime objects directly
        py_datetimes = []
        for t in time_datetimes:
            if isinstance(t, datetime.datetime):
                py_datetimes.append(t)
            else:
                # Convert manually from cftime
                py_datetimes.append(
                    datetime.datetime(t.year, t.month, t.day)
                )

    return py_datetimes

# Lab 7
def matmul_loops(A, B):
    """
    Matrix multiplication using explicit Python loops.
    C[i,j] = sum(A[i,:] * B[:,j])
    """
    N = A.shape[0]
    C = np.zeros((N, N))

    for i in range(N):
        for j in range(N):
            C[i, j] = np.sum(A[i, :] * B[:, j])

    return C

def run_test(N):
    print(f"\nMatrix size: {N} x {N}")

    # Create random matrices
    A = np.random.rand(N, N)
    B = np.random.rand(N, N)

    # ---------------------------------------------------------
    # 1. Nested for-loop version
    # ---------------------------------------------------------
    t0 = time.perf_counter()
    C_loops = matmul_loops(A, B)
    t1 = time.perf_counter()

    loop_time = t1 - t0
    print(f"Nested loops time: {loop_time:.4f} seconds")

    # ---------------------------------------------------------
    # 2. NumPy @ operator
    # ---------------------------------------------------------
    t0 = time.perf_counter()
    C_numpy = A @ B
    t1 = time.perf_counter()

    numpy_time = t1 - t0
    print(f"NumPy @ time:      {numpy_time:.4f} seconds")

    # ---------------------------------------------------------
    # Verify correctness
    # ---------------------------------------------------------
    same = np.allclose(C_loops, C_numpy)
    print(f"Results identical: {same}")

    # ---------------------------------------------------------
    # Speedup factor
    # ---------------------------------------------------------
    if numpy_time > 0:
        print(f"Speedup (loops / NumPy): {loop_time / numpy_time:.1f}x")
