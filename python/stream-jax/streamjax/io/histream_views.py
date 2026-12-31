"""stream-engine single views, principal planes, hemispherical sets and UAV poses."""
from __future__ import annotations

from math import acos, atan2, cos, degrees, hypot, pi, radians, sin, sqrt
from typing import NamedTuple


class HiStreamView(NamedTuple):
    """Camera angles in degrees and optional local position (north, up, east) in metres."""
    zenith_deg: float
    azimuth_deg: float
    position: tuple[float, float, float] | None = None
    heading_deg: float | None = None


# 数值字段缺失或为空时采用默认值。
def _number(record, name, default):
    value = record.get(name)
    return default if value is None or value == "" else float(value)


def _cruise_positions(sensor, scene):
    """Yield local positions (m) and heading (degrees), wrapping horizontal coordinates at scene edges.
    """
    width = max(0.0001, _number(scene, "x", 60.0))
    depth = max(0.0001, _number(scene, "y", 60.0))
    x = _number(sensor, "positionX", width * 0.5) % width
    z = _number(sensor, "positionY", depth * 0.5) % depth
    height = max(0.01, _number(sensor, "height", 3000.0))
    heading = _number(sensor, "cruiseHeading", 90.0) % 360.0
    step = max(0.01, _number(sensor, "cruiseStep", 25.0))
    count = min(10_000, max(1, int(_number(sensor, "cruiseCount", 20))))
    route = sensor.get("cruiseRoute", "line")

    # 在水平范围内周期折返位置，限制最低高度并归一化航向。
    def pose(px, py, pz, direction):
        return (px % width, max(0.01, py), pz % depth), direction % 360.0

    if route == "rectangle":
        horizontal = min(width, max(min(step, width), _number(sensor, "cruiseRectangleWidth", min(width / 4, 500.0))))
        vertical = min(depth, max(min(step, depth), _number(sensor, "cruiseRectangleHeight", min(depth / 4, 500.0))))
        left, right = x - horizontal / 2, x + horizontal / 2
        near, far = z - vertical / 2, z + vertical / 2
        sides = (
            (horizontal, left, near, 1, 0, 0.0),
            (vertical, right, near, 0, 1, 90.0),
            (horizontal, right, far, -1, 0, 180.0),
            (vertical, left, far, 0, -1, 270.0),
        )
        for index in range(count):
            distance = (index * step) % (2 * (horizontal + vertical))
            for length, px, pz, dx, dz, direction in sides:
                if distance < length:
                    yield pose(px + dx * distance, height, pz + dz * distance, direction)
                    break
                distance -= length
        return
    if route == "random":
        seed = max(1, int(_number(sensor, "cruiseRandomSeed", 1))) & 0xFFFFFFFF
        for index in range(count):
            if index < count - 1:
                seed = (1664525 * seed + 1013904223) & 0xFFFFFFFF
                heading = seed * (360.0 / 2**32)
            yield pose(x, height, z, heading)
            x = (x + step * cos(radians(heading))) % width
            z = (z + step * sin(radians(heading))) % depth
        return

    span = step * max(1, count - 1)
    dx = _number(sensor, "cruiseTargetX", x + span * cos(radians(heading))) - x
    dz = _number(sensor, "cruiseTargetY", z + span * sin(radians(heading))) - z
    dy = max(0.01, _number(sensor, "cruiseTargetZ", height)) - height
    length = sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1.0e-6:
        dx, dy, dz = step * cos(radians(heading)), 0.0, step * sin(radians(heading))
        length = step
    if hypot(dx, dz) >= 1.0e-6:
        heading = degrees(atan2(dz, dx))
    for index in range(count):
        phase = (index * step) % (2 * length)
        forward = phase < length
        distance = (phase if forward else 2 * length - phase) / length
        yield pose(x + dx * distance, height + dy * distance, z + dz * distance,
                   heading if forward else heading + 180.0)


def project_views(sensor, scene, control, light):
    """Expand native view flags into explicit camera angles and poses."""
    zenith = min(89.999, max(0.0, _number(sensor, "vza", 0.0)))
    azimuth = _number(sensor, "vaa", 0.0) % 360.0
    if sensor.get("projection", "parallel") == "perspective":
        if sensor.get("cruiseEnabled") or control.get("uavTraverse"):
            return tuple(HiStreamView(zenith, (heading + azimuth + 180.0) % 360.0, position, heading)
                         for position, heading in _cruise_positions(sensor, scene))
        return (HiStreamView(zenith, azimuth),)

    principal, hemisphere = sensor.get("principalPlane"), sensor.get("hemisphere")
    if not principal and not hemisphere:
        return (HiStreamView(zenith, azimuth),)
    candidates = []
    if principal:
        solar_azimuth = _number(light, "azimuth", 0.0)
        candidates.extend(HiStreamView(abs(angle), (solar_azimuth + offset + (180.0 if angle < 0 else 0.0)) % 360.0)
                          for offset in (0.0, 90.0) for angle in range(-75, 76, 5))
    if hemisphere:
        golden_degrees = 180.0 * (3.0 - sqrt(5.0))
        extent = 1.0 - cos(pi * 75.0 / 180.0)
        candidates.extend(HiStreamView(degrees(acos(1.0 - extent * i / 127.0)), (i * golden_degrees) % 360.0)
                          for i in range(128))
    unique = {}
    for view in candidates:
        key = (0, 0) if view.zenith_deg < 1.0e-6 else (
            int(view.zenith_deg * 10_000 + 0.5), int(view.azimuth_deg * 10_000 + 0.5))
        unique.setdefault(key, view)
    return tuple(unique.values())
