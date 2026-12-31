"""Compare model-5 child traversal with the native shader compiled against GLM."""

import os
from pathlib import Path
import re
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.geometry.voxel_hex_lod import cone_segment_diameter, hierarchy_transmission, overlap_log_ratio

MODELS = Path(__file__).resolve().parents[4] / "models"


# 按函数边界抽取原生着色器实现。
def native_function(source, name):
    start = source.index("float " + name + "(")
    return source[start : source.index("\n}", start) + 2]


# 借助 GLM 编译用于层次遍历对照的可执行程序。
def compile_shader(tmp_path):
    glsl = (MODELS / "engine/shared/shader/histream/functions.glsl").read_text()
    methods = "\n".join(
        native_function(glsl, name) for name in ("HierarchyTransmission", "ResolveHierarchyTransmission")
    )
    methods = re.sub(r"(?<![\w.])(\d+\.\d+(?:[eE][+-]?\d+)?)(?!\w)", r"\1f", methods)
    cpp = tmp_path / "reference.cpp"
    cpp.write_text(
        r"""
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <vector>
#include <glm/glm.hpp>
#include "hexprojection.h"
using namespace glm;
struct Hex { float a, ax, ay, az; vec4 children[6]; };
std::vector<Hex> voxelHexs(1);
bool enabled;
bool ConeLODEnabled() { return enabled; }
vec3 coneOrigin, coneAxis;
float coneBaseDiameter, coneDiameterSlope;
"""
        + methods
        + r"""
int main() {
    std::cout << std::setprecision(10);
    std::vector<hexprojection::Cell> finest;
    voxelHexs[0].a = 2;
    for (int depth=0; depth<3; ++depth) {
        int n=1<<depth;
        voxelHexs[0].children[depth]=vec4(voxelHexs.size(),n,0,0);
        for (int i=0; i<n*n*n; ++i) {
            Hex node{};
            std::cin >> node.ax >> node.ay >> node.az;
            voxelHexs.push_back(node);
            if (depth==2) finest.push_back({node.ax,node.ay,node.az,0.f});
        }
    }
    auto other=finest;
    std::reverse(other.begin(),other.end());
    for(int axis=0;axis<3;++axis)
        std::cout << hexprojection::overlapLogRatio(finest,other,4,axis,1.6f) << ' ';
    float diameter;
    vec3 start, end, low(0.f);
    while(std::cin >> start.x >> start.y >> start.z >> end.x >> end.y >> end.z >> diameter) {
        coneAxis=vec3(1.f,0.f,0.f);
        coneDiameterSlope=0.f;
        coneBaseDiameter=diameter;
        enabled=diameter>=0;
        std::cout << ResolveHierarchyTransmission(0,start,end,low,1.6f) << ' ';
    }
}
""",
        encoding="utf8",
    )
    binary = tmp_path / "reference"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-I",
            str(MODELS / "nvpro_core/third_party/glm"),
            "-I",
            str(MODELS / "engine/shared/geometry"),
            str(cpp),
            "-o",
            str(binary),
        ],
        check=True,
    )
    return binary


# 核对子节点遍历、锥形插值和共享面修正。
def test_child_traversal_cone_interpolation_and_shared_faces(tmp_path):
    binary = compile_shader(tmp_path)
    levels = tuple(np.random.default_rng(123 + n).uniform(0.03, 1.7, (n, n, n, 3)) for n in (1, 2, 4))
    levels[-1][2, 1, :2] = 0.0
    rays = np.array(
        [
            [-0.3, 0.15, 0.27, 1.2, 0.55, 0.83, -0.1],
            [1.2, 0.55, 0.83, -0.3, 0.15, 0.27, 0.37],
            [0.2, 0.41, 0.12, 0.51, 0.23, 0.47, 0.82],
            [0, 0, 0, 1, 1, 1, 0.0625],
            [0, 0.1, 1, 1, 0.1, 1, 0.2],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.4],
            [2, 2, 2, 3, 3, 3, 2.0],
            [-0.1, 0.75, 0.5, 1.1, 0.75, 0.5, 0.5],
        ]
    )
    inp = np.concatenate([*(level.ravel() for level in levels), rays.ravel()])
    expected = np.fromstring(
        subprocess.check_output([binary], input=" ".join(map(str, inp)), text=True), sep=" "
    )
    with jax.experimental.enable_x64():
        values = jnp.asarray(levels[-1])
        comparison = [overlap_log_ratio(values, values[::-1, ::-1, ::-1], axis, 1.6) for axis in range(3)]
        np.testing.assert_allclose(comparison, expected[:3], atol=8e-8)
        for ray, native in zip(rays, expected[3:], strict=True):
            actual = hierarchy_transmission(
                levels, ray[:3], ray[3:6], np.zeros(3), 1.6, cone_diameter=None if ray[-1] < 0 else ray[-1]
            )
            np.testing.assert_allclose(actual, native, atol=2e-7)


# 检查跨子格及层级混合过程的导数。
def test_differentiation_through_child_crossings_and_cone_blend():
    with jax.experimental.enable_x64():
        levels = (jnp.ones((1, 1, 1, 4)) * 0.3, jnp.arange(32.0).reshape(2, 2, 2, 4) / 29)

        # 扰动路径和细层参数后求层次透过率。
        def evaluate(x):
            start = jnp.array([-0.3, 0.17, 0.23])
            end = jnp.array([1.14, x[0], 0.62])
            diameter = cone_segment_diameter(start, end, jnp.zeros(3), jnp.array([1.0, 0.0, 0.0]), x[1], 0.12)
            return hierarchy_transmission(
                (levels[0], levels[1] * x[2]), start, end, jnp.zeros(3), 2.0, cone_diameter=diameter
            )

        x = jnp.array([0.63, 0.52, 0.84])
        h = 1.0e-5
        finite = jnp.stack([(evaluate(x + h * e) - evaluate(x - h * e)) / (2 * h) for e in jnp.eye(3)])
        for derivative in (jax.jacfwd(evaluate), jax.jacrev(evaluate)):
            np.testing.assert_allclose(jax.jit(derivative)(x), finite, rtol=1.0e-8, atol=1.0e-9)


def test_model5_beta_uses_contiguous_clipped_flights(tmp_path):
    """Two adjacent roots, signed correction, reversed ray and a broken connection."""
    from types import SimpleNamespace
    from streamjax.geometry.voxel_hex_lod import VoxelHexLOD
    from streamjax.geometry.voxel_rays import voxel_paths
    from streamjax.radiation.voxel_rt import _hex_optical_depth

    shader = (MODELS / "engine/shared/shader/histream/functions.glsl").read_text()
    function = native_function(shader, "HierarchyTransmission")
    begin = shader.index(
        "float entry = 0.0;", shader.index("float transmission = ResolveHierarchyTransmission")
    )
    end = shader.index("return vec2(transmission", begin)
    clause = shader[begin:end]
    native = (
        function
        + """
    float interaction(int mediumId, vec3 parentMin, vec3 start, vec3 end) {
        vec3 delta = end-start;
        float transmission = HierarchyTransmission(mediumId, 0, start, end, parentMin, 1.0);
    """
        + clause
        + "\nreturn transmission; }"
    )
    native = re.sub(r"(?<![\w.])(\d+\.\d+(?:[eE][+-]?\d+)?)(?!\w)", r"\1f", native)
    cpp = tmp_path / "overlap.cpp"
    cpp.write_text(
        """
    #include <iostream>
    #include <iomanip>
    #include <glm/glm.hpp>
    using namespace glm;
    struct Hex { float ax,ay,az; vec4 children[8]; };
    Hex voxelHexs[4]{};
    bool overlapHasPrevious;
    vec3 overlapPreviousMin,overlapPreviousEnd,overlapPreviousSpan;
    """
        + native
        + """
    int main() {
        std::cout << std::setprecision(10);
        int reverse; float crossing, beta;
        while (std::cin >> reverse >> crossing >> beta) {
            overlapHasPrevious = false;
            for (int i=0; i<2; ++i) {
                voxelHexs[i].children[0]=vec4(2+i,1,0,0);
                voxelHexs[i].children[6]=vec4(beta,-beta,0,1);
                voxelHexs[2+i].ax=voxelHexs[2+i].ay=voxelHexs[2+i].az=.6f;
            }
            auto point = [&](float u){
                return vec3(reverse ? 2.f-u : u, .5f+.15f*(u-crossing), .25f+.05f*(u+.25f));
            };
            vec3 last=point(-.25f); float transmission=1.f;
            int owner=0;
            for (float u : {.5f, crossing, 1.5f}) {
                owner = u < 1.f ? reverse : 1-reverse;
                auto hit=point(u);
                transmission *= interaction(owner,vec3(owner,0,0),last,hit);
                last=hit;
            }
            std::cout << transmission << '\\n';
        }
    }
    """
    )
    binary = tmp_path / "overlap"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-I",
            str(MODELS / "nvpro_core/third_party/glm"),
            str(cpp),
            "-o",
            str(binary),
        ],
        check=True,
    )
    scenarios = [
        (reverse, crossing, beta)
        for reverse in (0, 1)
        for crossing in (0.9994, 0.993)
        for beta in (-0.48, 0.48)
    ]
    reference = np.fromstring(
        subprocess.check_output(
            [binary], text=True, input="\n".join(f"{rev} {c} {b}" for rev, c, b in scenarios)
        ),
        sep=" ",
    )
    with jax.experimental.enable_x64():
        k = jnp.full((2, 1, 1, 1, 4), 0.6)
        for (reverse, crossing, beta), native_value in zip(scenarios, reference, strict=True):
            origin = jnp.array([2.25 if reverse else -0.25, 0.5 + 0.15 * (-0.25 - crossing), 0.25])
            direction = jnp.array([-1.0 if reverse else 1.0, 0.15, 0.05])
            direction /= jnp.linalg.norm(direction)
            track = voxel_paths(origin, direction, (2, 1, 1), jnp.zeros(3), jnp.ones(3))
            faces = jnp.broadcast_to(jnp.array([beta, -beta, 0.0, 0.0, 0.0, 0.0]), (2, 6))
            grid = SimpleNamespace(
                hex_lod=VoxelHexLOD(jnp.arange(2), (k,)),
                origin=jnp.zeros(3),
                spacing=jnp.ones(3),
                lad=jnp.ones(2),
                exterior_leaf_cells=None,
                hex_medium=SimpleNamespace(face_beta=faces),
            )
            _, depth = _hex_optical_depth(
                grid, track, track.linear_indices, jnp.zeros_like(track.valid), origin, direction, None
            )
            np.testing.assert_allclose(jnp.exp(-depth.sum()), native_value, rtol=2.0e-7)
    # Positive and negative beta only affect geometrically connected flights.
    assert abs(reference[0] - reference[1]) > 0.05
    assert reference[2] == reference[3]
