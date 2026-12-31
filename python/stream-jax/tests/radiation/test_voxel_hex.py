"""Replay native heterogeneous-cell extinction and shared-face gap statistics."""

import os
from pathlib import Path
import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from streamjax.geometry.voxel_hex import VoxelHex, voxel_hex_from_masks
from streamjax.io.histream_hex import prepare_hex_foliage
from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics, VoxelScene, voxel_rt


# 核对模型 10 间隙率、光学厚度及其参数导数。
def test_native_model10_gap_statistics_optical_depth_and_derivatives(tmp_path):
    header_dir = Path(__file__).resolve().parents[4] / "models/engine/shared/geometry"
    source = tmp_path / "hex.cpp"
    source.write_text(
        """
#include <iomanip>
#include <iostream>
#include "hexneighbors.h"
int main() {
    std::cout << std::setprecision(12);
    for (int axis = 0; axis < 3; ++axis) {
        uint64_t first, second;
        std::cin >> first >> second;
        const double gapA = hexneighbors::gap({first}, 16);
        const double gapB = hexneighbors::gap({second}, 16);
        std::cout << hexneighbors::axisQ(gapA, .65, 1., 16) << ' '
                  << hexneighbors::axisQ(gapB, .8, 1., 16) << ' '
                  << hexneighbors::beta({first}, {second}, 16) << '\\n';
    }
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "native-hex"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-I", str(header_dir), str(source),
                    "-o", str(binary)], check=True)
    masks = ((0b0101001011001010, 0b0010110011100010),
             (0b0111010011001110, 0b0111010111001010),
             (0, 0b0000000011110000))
    native = np.loadtxt(subprocess.check_output([binary], text=True,
                       input="\n".join(f"{a} {b}" for a, b in masks) + "\n").splitlines())
    raw = np.array(masks, dtype=np.uint16).T[:, :, None]
    occupied = ((raw >> np.arange(16, dtype=np.uint16)) & 1).astype(bool).reshape(1, 2, 1, 3, 4, 4)
    shape = (1, 2, 1)
    with jax.experimental.enable_x64():
        density = jnp.array([.65, .8]).reshape(shape)
        hex_medium = jax.jit(voxel_hex_from_masks)(density, occupied, 1.)
        np.testing.assert_allclose(hex_medium.axis_q.reshape(2, 3), native[:, :2].T, atol=7e-8)
        np.testing.assert_allclose(hex_medium.face_beta[0, :, 0, [2, 3]], [[0., native[1, 2]], [native[1, 2], 0.]],
                                   atol=7e-8)
        np.testing.assert_array_equal(hex_medium.face_beta[..., [0, 1, 4, 5]], 0.)

        initial = jnp.array([native[1, 0], native[1, 1], native[1, 2]])
        rays = (jnp.array([[.5, 2.5, .5]]), jnp.array([[0., -1., 0.]]))
        light = VoxelIllumination(jnp.array([0., 1., 0.]), 1., 0.)
        optics = VoxelOptics(jnp.zeros((1, 1)), jnp.zeros((1, 1)))

        # 由相机覆盖率的补数求透过率。
        def transmission(q):
            axis_q = hex_medium.axis_q.at[0, :, 0, 1].set(q[:2])
            beta = hex_medium.face_beta.at[0, 0, 0, 3].set(q[2])
            grid = VoxelScene(jnp.zeros(shape, dtype=jnp.int32), jnp.zeros(3), jnp.ones(3), 0.,
                              False, 297., 297., hex_medium=VoxelHex(density, axis_q, beta))
            image = voxel_rt(grid, optics, light, jnp.array([680.]), rays,
                             collision_orders=1, max_steps=4)
            return 1. - image.coverage[0]

        transmission = jax.jit(transmission)
        expected = np.exp(-(.65 * native[1, 0] + .8 * native[1, 1] - native[1, 2]))
        np.testing.assert_allclose(transmission(initial), expected, rtol=1e-10)
        derivative = expected * np.array([-.65, -.8, 1.])
        for transform in (jax.jacfwd, jax.jacrev):
            np.testing.assert_allclose(transform(transmission)(initial), derivative, rtol=1e-10)


# 用原生 HEX 结果检查 OBJ 投影及单元描述量。
def test_obj_projection_and_cell_descriptors_match_native_hexvoxel(tmp_path):
    header_dir = Path(__file__).resolve().parents[4] / "models/engine/shared/geometry"
    source = tmp_path / "obj.cpp"
    source.write_text(
        """
#include <array>
#include <iomanip>
#include <iostream>
#include "hexneighbors.h"
#include "hexvoxel.h"
int main(int argc, char** argv) {
    hexvoxel::HexScene scene;
    std::string error;
    if (argc != 2 || !hexvoxel::loadObj(argv[1], 1.f, scene, &error)) return 1;
    const auto result = hexvoxel::compute(scene, {}, nullptr, 0);
    if (result.voxels.size() != 2) return 2;
    std::cout << std::setprecision(12);
    for (const auto& cell : result.voxels) {
        std::cout << cell.hex.rho << ' ';
        for (int axis = 0; axis < 3; ++axis) {
            const double gap = hexneighbors::gap(cell.coverMask[axis], 4096);
            std::cout << hexneighbors::axisQ(gap, cell.hex.rho, 1., 4096) << ' ';
        }
    }
    std::cout << hexneighbors::beta(result.voxels[0].coverMask[1], result.voxels[1].coverMask[1], 4096);
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "obj-hex"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", str(header_dir), str(source),
                    str(header_dir / "hexvoxel.cpp"), "-o", str(binary)], check=True)
    triangles = np.array([[[.08, .3, .24], [.91, .8, .64], [.3, .2, .87]],
                          [[.11, 1.4, .17], [.89, 1.5, .68], [.4, 1.6, .83]]], dtype=np.float32)
    asset = tmp_path / "leaves.obj"
    obj = "\n".join("v " + " ".join(map(str, v)) for v in triangles.reshape(-1, 3))
    asset.write_text(obj + "\nf 1 2 3\nf 4 5 6\n", encoding="utf-8")
    native = np.fromstring(subprocess.check_output([binary, asset], text=True), sep=" ")
    result = prepare_hex_foliage(triangles, np.ones((1, 2, 1), bool), np.zeros(3), 1.)
    np.testing.assert_allclose(result.density.ravel(), native[[0, 4]], atol=4e-8)
    np.testing.assert_allclose(result.axis_q.reshape(2, 3), native[[1, 2, 3, 5, 6, 7]].reshape(2, 3), atol=2e-7)
    np.testing.assert_allclose(result.face_beta[0, 0, 0, 3], native[-1], atol=2e-7)
