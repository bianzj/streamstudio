"""Reader for FacetRT / FacetEB results in JSON or binary format (docs/facet-binary-output.md).

    from facet_result import load
    r = load("out/facetrt.json")            # JSON or binary result, same call
    r["sunlit"]                              # numpy float32 array (shape as documented)
    r["meta"]                                # everything that is not a large array
    r = load(path, mmap=True)                # binary arrays as numpy.memmap (not read into memory)

JSON-mode arrays (plain lists) are returned as float32 arrays with the documented shapes so that both
formats give the same result. Run as a script to print a summary: python facet_result.py result.json
"""
import json
import os
import sys

import numpy as np

# Documented shapes of the large arrays (see docs/facet-binary-output.md): n = facets, s = sides = 2n.
_PER_SIDE = ("sunlit", "radiosity", "lightEnhancement", "temperature", "temperatureSunlit", "temperatureShaded",
             "netRadiation", "sensibleHeat", "latentHeat", "storageHeat", "photovoltaicPower")


# 仅检查字典是否声明类型、文件和偏移，实际形状由加载步骤解析。
def _is_descriptor(value):
    return isinstance(value, dict) and "dtype" in value and "file" in value and "offset" in value


# 按小端类型、字节偏移和形状读取数组，支持只读映射或一次载入。
def _read_descriptor(directory, desc, mmap):
    path = os.path.join(directory, desc["file"])
    dtype = np.dtype("<" + {"float32": "f4", "int32": "i4", "float64": "f8"}[desc["dtype"]])
    shape = tuple(desc.get("shape") or [desc["length"]])
    if mmap:
        return np.memmap(path, dtype=dtype, mode="r", offset=int(desc["offset"]), shape=shape)
    return np.fromfile(path, dtype=dtype, count=int(desc["length"]), offset=int(desc["offset"])).reshape(shape)


def load(path, mmap=False):
    """Load a facetrt.json / faceteb.json result. Returns a dict: every array field as a numpy array,
    scalar/object fields as they are, plus ``meta`` (the JSON document without the large arrays) and
    ``format`` ("json" or "binary")."""
    path = str(path)
    directory = os.path.dirname(os.path.abspath(path))
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    result = {"format": doc.get("format", "json")}
    meta = {}
    n = doc.get("facetCount")
    wavelengths = doc.get("wavelengths", [])
    bands = max(wavelengths["length"] if _is_descriptor(wavelengths) else len(wavelengths), 1)
    shapes = {}
    if n is not None:
        sides = 2 * int(n)
        shapes = {
            "vertexPositions": (int(n), 3, 3),
            "bandRadiosity": (bands, sides),
            "bandStates": (bands, sides, 2),
        }
    for key, value in doc.items():
        if _is_descriptor(value):
            array = _read_descriptor(directory, value, mmap)
        elif key in _PER_SIDE or key in ("vertexPositions", "bandRadiosity", "bandStates"):
            array = np.asarray(value, dtype=np.float32)
            if key in _PER_SIDE and n is not None and array.shape not in ((0,), (sides,)):
                raise ValueError(f"{key}: expected {sides} values, got shape {array.shape}")
        elif isinstance(value, list) and value and isinstance(value[0], (int, float)) and len(value) > 1024:
            array = np.asarray(value, dtype=np.float32)
        else:
            result[key] = value
            meta[key] = value
            continue
        shape = shapes.get(key)
        if shape is not None and array.shape != shape:
            if array.ndim != 1 or array.size != int(np.prod(shape)):
                raise ValueError(f"{key}: expected shape {shape}, got {array.shape}")
            array = array.reshape(shape)
        result[key] = array
    result["meta"] = meta
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(64)
    data = load(sys.argv[1])
    print("format:", data["format"])
    for key, value in data.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: {value.dtype} {tuple(value.shape)}")
