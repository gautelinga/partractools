"""A partrac case: the parameter file, its stamp list, the mesh and the field files, as
partrac's dolfin loaders read them (modes tet, triangle, fenics, tetfreq, trianglefreq).

    write_params(path, prm)              key=value lines; True and False as true and false
    read_params(path)                    key -> value, as written
    params_text(lines, changes)          a parameter file's lines with keys set, added or dropped
    set_walls(path, facets, markers)     wall_upgrade, wall_facets and wall_markers set in a file
    write_stamps(path, stamps, mode)     "t file" lines; mode "a" appends
    read_stamps(path)                    [(numbers as written, file)]
    stamps_text(entries)                 (numbers, file) entries as lines
    write_mesh(path, mesh)               mesh.h5 in dolfin's layout, from a dolfin Mesh
    write_mesh(path, x, cells)           ... or from arrays, serially
    write_fields(path, fields)           Functions into up_N.h5 in dolfin's layout

Only the standard library at import; the HDF5 writers import femtools (and dolfin for a
Mesh or Functions) where they are used. They write what `dolfin.HDF5File.write` writes,
compressed (`femtools.dolfin_layout`). A dolfin Mesh or Functions are written
collectively, by every rank; the text files by whoever calls, so under MPI by one rank.
"""


def _value(v):
    return ("true" if v else "false") if isinstance(v, bool) else str(v)


def write_params(path, prm):
    """`prm` (key -> value, in order) as key=value lines."""
    with open(path, "w") as f:
        f.write("".join("{}={}\n".format(k, _value(v)) for k, v in prm.items()))


def read_params(path):
    """key -> value (strings, stripped) of a parameter file; blank and # lines skipped."""
    prm = {}
    with open(path) as f:
        for line in f:
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                prm[k.strip()] = v.strip()
    return prm


def params_text(lines, changes):
    """The parameter file `lines` with the keys in `changes` set: a key the lines do not
    hold is appended, and one set to None is left out."""
    out, seen = [], set()
    for line in lines:
        if "=" in line and not line.strip().startswith("#"):
            k = line.split("=", 1)[0].strip()
            if k in changes:
                seen.add(k)
                if changes[k] is None:
                    continue
                out.append("%s=%s" % (k, _value(changes[k])))
                continue
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    for k, v in changes.items():
        if k not in seen and v is not None:
            out.append("%s=%s" % (k, _value(v)))
    return "\n".join(out) + "\n"


WALL_KEYS = ("wall_upgrade", "wall_facets", "wall_markers")


def set_walls(path, facets, markers):
    """The parameter file `path` with `wall_upgrade=true`, `wall_facets=facets` (the facet
    file, relative to the case) and `wall_markers=markers` (a list as `5,6,7:106`, or
    integers), set where present and appended where not; `facets` None drops all three."""
    if facets is None:
        changes = dict.fromkeys(WALL_KEYS)
    else:
        if not isinstance(markers, str):
            markers = ",".join(str(int(m)) for m in markers)
        if not markers.strip():
            raise ValueError("wall_facets needs wall_markers: an empty list names no wall")
        changes = dict(zip(WALL_KEYS, (True, facets, markers)))
    with open(path) as f:
        text = params_text(f.read().split("\n"), changes)
    with open(path, "w") as f:
        f.write(text)


def stamps_text(entries):
    """(numbers, file) entries as lines `n... file`; a single number may stand alone."""
    return "".join(" ".join([str(n) for n in (nums if isinstance(nums, (list, tuple))
                                                else [nums])] + [f]) + "\n"
                   for nums, f in entries)


def write_stamps(path, stamps, mode="w"):
    """`stamps`, (time, file) pairs, one line each: `timestamps.dat`. A time is written as
    `str` gives it, so a caller wanting a format passes a string."""
    with open(path, mode) as f:
        f.write(stamps_text(stamps))


def read_stamps(path):
    """[(numbers as written, file)] of a stamp list: `t file` lines of `timestamps`, or
    `t a file` and `omega phi a file` of `freqstamps`; blank and # lines skipped."""
    entries = []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if tok and not tok[0].startswith("#"):
                entries.append((tok[:-1], tok[-1]))
    return entries


def write_mesh(path, mesh, cells=None):
    """The mesh as dolfin writes it: a dolfin Mesh (collective), or with `cells` the vertex
    coordinates `mesh` and the cells, triangles or tetrahedra (serial)."""
    from femtools import dolfin_layout
    if cells is None:
        dolfin_layout.write_mesh(path, mesh)
    else:
        dolfin_layout.write_mesh_arrays(path, mesh, cells)


def write_fields(path, fields, mode="w"):
    """Functions (name -> Function, in order) into one file as dolfin writes them; the
    file is started over unless `mode` is "a". Collective."""
    from femtools.dolfin_layout import write_function
    for i, (name, u) in enumerate(fields.items()):
        write_function(path, u, name, mode=mode if i == 0 else "a")

