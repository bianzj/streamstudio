"""Geometry replay against the plate/ground Vulkan ray-query export at 512 px."""

import json
from pathlib import Path

import numpy as np

from streamjax.geometry.facet_sunlit import projected_sunlit
from streamjax.radiation.facet_graph import facet_areas_from_vertices, load_facet_graph
from streamjax.radiation.facet_rt import build_visibility_graph


# 与原生 GPU 的面元可见性图比较天空、地面和边计数。
def test_native_gpu_geometry():
    fixture = Path(__file__).with_name("facetrt_reference")
    native = json.loads((fixture / "geometry512.json").read_text())
    vertices = np.asarray(
        json.loads((fixture / "native.json").read_text())["vertexPositions"], dtype=np.float32
    ).reshape(-1, 3, 3)
    size = native["rasterSize"]
    sun = np.array([-0.3535533905932738, np.sqrt(0.75), 0.3535533905932738])
    actual = projected_sunlit(vertices, sun, size, native["jitter"], 1.001, 1e-4)
    np.testing.assert_allclose(actual, np.asarray(native["sunlit"]).reshape(-1, 2), rtol=0, atol=1.5e-5)
    expected = load_facet_graph(
        fixture / "visibility512.csr", facet_areas=facet_areas_from_vertices(vertices)
    )
    model = build_visibility_graph(
        vertices,
        is_ground=np.arange(len(vertices)) > 0,
        raster_size=size,
        directions_count=native["hemisphereDirections"],
        ray_batch_size=32768,
    )
    for field in ("row_offsets", "receiver", "neighbor", "ground_side", "ground_weight"):
        np.testing.assert_array_equal(getattr(model, field), getattr(expected, field))
    for field in ("denominator", "ground_count", "sky_count", "edge_count"):
        # Native/JAX float intersections can assign a boundary ray to either
        # neighboring triangle. Four weighted counts correspond to two rays.
        a, b = (np.asarray(getattr(graph, field), dtype=np.int64) for graph in (model, expected))
        np.testing.assert_allclose(a, b, rtol=0, atol=4)
