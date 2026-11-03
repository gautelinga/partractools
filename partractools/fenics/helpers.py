from mpi4py import MPI
import dolfin as df
import os
import numpy as np
import matplotlib.tri as tri
from femtools.periodic import periodic_box
from partractools.case import read_params, read_stamps


comm = MPI.COMM_WORLD

class DolfinParams():
    def __init__(self, input_file):
        self.dolfin_params = dict()
        for key, val in read_params(input_file).items():
            if val in ["true", "TRUE"]:
                val = "True"
            elif val in ["false", "FALSE"]:
                val = "False"
            try:
                self.dolfin_params[key] = eval(val)
            except:
                self.dolfin_params[key] = val

    def __getitem__(self, key):
        if key in self.dolfin_params:
            return self.dolfin_params[key]
        else:
            return None

    def __str__(self):
        string = ""
        for key, val in self.dolfin_params.items():
            string += "{}: {}\n".format(key, val)
        return string


class Timestamps():
    def __init__(self, input_file):
        self.ts = []
        self.dirname = os.path.dirname(input_file)
        for nums, filename_loc in read_stamps(input_file):
            self.ts.append([float(nums[0]), os.path.join(self.dirname, filename_loc)])

    def __getitem__(self, i):
        return self.ts[i]

    def items(self):
        return self.ts


def PeriodicBC(periodic, dim, x_min, x_max):
    """Identifies the upper faces of [x_min, x_max] with the lower ones along the
    periodic axes (femtools.periodic, compiled)."""
    return periodic_box(x_max[:dim], df.DOLFIN_EPS_LARGE, periodic[:dim], x_min[:dim],
                        map_tol=1e-10)


def mpi_max(x):
    dim = x.shape[1]
    maxVal = np.zeros(dim)
    maxVal[:] = x.max(axis=0)
    comm.Barrier()
    comm.Allreduce(MPI.IN_PLACE, maxVal, op=MPI.MAX)
    comm.Barrier()
    return maxVal


def mpi_min(x):
    dim = x.shape[1]
    minVal = np.zeros(dim)
    minVal[:] = x.min(axis=0)
    comm.Barrier()
    comm.Allreduce(MPI.IN_PLACE, minVal, op=MPI.MIN)
    comm.Barrier()
    return minVal

class Btm(df.SubDomain):
    def __init__(self, x_min, x_max):
        self.x_min = x_min
        self.x_max = x_max
        super().__init__()

    def inside(self, x, on_bnd):
        return on_bnd and x[1] < self.x_min[1] + df.DOLFIN_EPS_LARGE


def parse_element(string):
    if string[:-1] == "P":
        el = "Lagrange"
    return el, int(string[-1])


def mesh2triang(mesh):
    xy = mesh.coordinates()
    return tri.Triangulation(xy[:, 0], xy[:, 1], mesh.cells())