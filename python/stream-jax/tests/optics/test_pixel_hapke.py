"""STREAM Hapke anchors, lookup and moisture response against native CPU."""

import os
from pathlib import Path
import shlex
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental import enable_x64

from streamjax.optics.hapke import build_hapke_table, hapke, hapke_at


NATIVE = Path(__file__).resolve().parents[4] / "models/engine/shared/imaging"
DRIVER = r"""
#include "thermal_view.h"
#include <iomanip>
#include <iostream>
#include <string>

int main()
{
    std::cout << std::setprecision(17);
    double roughness, dry;
    std::string wetField;
    int count;
    while (std::cin >> roughness >> dry >> wetField >> count) {
        dry = std::clamp(dry, 1e-6, 1.0);  // image.cpp class-table setup
        const double wet = stream::soilSaturatedEmissivity(dry, std::stod(wetField));
        stream::MoistureSoilEmissivity table;
        table.build(roughness, dry, wet);
        for (const auto* endpoint : {&table.dry, &table.wet})
            std::cout << endpoint->albedo() << ' '
                      << stream::hapkeHemisphericalEmissivity(roughness, endpoint->albedo()) << ' ';
        std::cout << '\n';
        for (int i = 0; i < count; ++i) {
            std::string angleField, moistureField;
            if (!(std::cin >> angleField >> moistureField)) return 2;
            const double angle = std::stod(angleField), moisture = std::stod(moistureField);
            const auto mixed = table.atT(angle, stream::Ad::seed(moisture, 0));
            const double safeAngle = std::isfinite(angle) ? angle : 0.0;
            std::cout << table.dry.at(angle) << ' ' << table.wet.at(angle) << ' '
                      << table.at(angle, moisture) << ' ' << mixed.d[0] << ' '
                      << stream::hapkeEmissivity(safeAngle, roughness, table.dry.albedo()) << '\n';
        }
    }
    return std::cin.eof() ? 0 : 3;
}
"""


# 准备像元 Hapke 原生参照接口。
@pytest.fixture(scope="module")
def native(tmp_path_factory):
    work = tmp_path_factory.mktemp("native-pixel-hapke")
    source, binary = work / "hapke_reference.cpp", work / "hapke_reference"
    source.write_text(DRIVER, encoding="utf-8")
    cflags = shlex.split(subprocess.check_output(["gdal-config", "--cflags"], text=True))
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2", *cflags, "-I", str(NATIVE),
                    str(source), "-o", str(binary)], check=True)

    # 分开返回干湿锚点和各角度的查找量。
    def reference(parameters, samples):
        fields = [*parameters, len(samples), *np.asarray(samples).ravel()]
        inputs = " ".join(map(str, fields)) + "\n"
        result = subprocess.run([str(binary)], input=inputs, text=True, capture_output=True, check=True)
        values = np.fromstring(result.stdout, sep=" ")
        return values[:4].reshape(2, 2), values[4:].reshape(len(samples), 5)

    return reference


# 核对干湿锚点及角度插值结果。
def test_anchors_and_angular_lookup_match_native(native, record_property):
    # Supplied wet, built-in gain, capped gain, wet below dry, minimum K,
    # and albedo endpoints. Values include class-like and saturation cases.
    materials = np.array([[.21, .82, .945], [1., .955, -1.], [2.4, .982, np.nan],
                          [4., .91, .82], [1e-10, .02, .78], [8., 1., np.inf],
                          [3.4, -.2, 4.0], [2.4, .055, .105]])
    grid = np.linspace(0., 90., 901)
    extra_angles = [-2., .036, 25.034, 55.067, 83.173, 89.973, 90.03, np.nan, np.inf]
    moistures = [np.nan, np.inf, -.1, .025, .05, .0501, .24, .55, 1., 1.2]
    samples = np.asarray([(angle, .24) for angle in grid]
                         + [(angle, moisture) for angle in extra_angles for moisture in moistures])
    with enable_x64():
        # 同时提取锚点反照率和定向查找结果。
        def table_values(material):
            roughness, dry, wet = material
            table = build_hapke_table(dry, roughness=roughness, wet_emissivity=wet)
            angles, moisture = jnp.asarray(samples).T
            wet_table = table._replace(dry_albedo=table.wet_albedo)
            angular = jnp.stack((hapke_at(table, angles), hapke_at(wet_table, angles),
                                 hapke_at(table, angles, moisture)), axis=-1)
            return jnp.stack((table.dry_albedo, table.wet_albedo)), angular

        albedo, angular = map(np.asarray, jax.jit(jax.vmap(table_values))(materials))
        np.testing.assert_allclose(hapke(55.067, .955, moisture=.24),
                                   hapke(55.067, .955, roughness=1., moisture=.24), rtol=1e-14)
    references = [native(material, samples) for material in materials]
    anchors = np.stack([result[0] for result in references])
    direction = np.stack([result[1] for result in references])
    np.testing.assert_allclose(albedo, anchors[..., 0], rtol=0., atol=2e-12)
    np.testing.assert_allclose(angular, direction[..., :3], rtol=0., atol=2e-12)
    # The normal fits reproduce the supplied hemispherical anchors. The nearly
    # zero K and tiny target cases can reach the native upper albedo bound.
    interior = [0, 1, 2, 3, 5, 7]
    targets = np.array([[.82, .945], [.955, .985], [.982, .995], [.91, .91], [1., 1.], [.055, .105]])
    np.testing.assert_allclose(anchors[interior, :, 1], targets, rtol=0., atol=2e-14)
    off_grid = np.abs(direction[:, 901:, 0] - direction[:, 901:, 4])
    assert np.max(off_grid) > 1e-7  # the probe distinguishes table interpolation from direct evaluation
    record_property("native_anchor_cases", materials.shape[0])
    record_property("native_direction_samples", materials.shape[0] * samples.shape[0])
    record_property("max_abs_albedo_error", np.max(np.abs(albedo - anchors[..., 0])))
    record_property("max_abs_directional_emissivity_error", np.max(np.abs(angular - direction[..., :3])))
    record_property("max_abs_lookup_vs_direct_off_grid", np.max(off_grid))


# 核查锚点、角度和水分响应的梯度。
@pytest.mark.parametrize("point", [(1.3, .862, .929, 74.137, .29), (.57, .903, .986, 53.047, .03)])
def test_anchor_lookup_and_moisture_gradients_match_native(native, point, record_property):
    # 按自动微分目标的顺序提取原生值。
    def numpy_reference(p):
        anchors, values = native(p[:3], [p[3:]])
        return np.r_[anchors[:, 0], values[0, 2]]

    # 将干湿反照率与指定角度的湿度响应组合求导。
    def forward(p):
        roughness, dry, wet, angle, moisture = p
        table = build_hapke_table(dry, roughness=roughness, wet_emissivity=wet)
        return jnp.stack((table.dry_albedo, table.wet_albedo, hapke_at(table, angle, moisture)))

    step = np.array([1e-5, 1e-6, 1e-6, 1e-5, 1e-6])
    perturbations = np.diag(step)
    expected = np.stack([(numpy_reference(np.asarray(point) + d) - numpy_reference(np.asarray(point) - d)) / (2 * h)
                         for d, h in zip(perturbations, step, strict=True)], axis=-1)
    with enable_x64():
        actual = np.asarray(jax.jit(jax.jacfwd(forward))(jnp.asarray(point)))
    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=5e-9)
    _, native_ad = native(point[:3], [point[3:]])
    np.testing.assert_allclose(actual[-1, -1], native_ad[0, 3], rtol=2e-12, atol=2e-14)
    assert float(actual[-1, 3]) < 0.0  # within the local angular interpolation segment
    if point[-1] < .05:
        assert actual[-1, -1] == 0.0
    else:
        assert actual[-1, -1] > 0.0
    record_property("max_abs_native_fd_jacobian_error", np.max(np.abs(actual - expected)))
    record_property("abs_native_ad_moisture_error", abs(float(actual[-1, -1]) - native_ad[0, 3]))
