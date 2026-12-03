"""JAX radiative-transfer entry points for stream-engine triangle and voxel scenes."""
from __future__ import annotations

from streamjax.geometry.camera import RayBundle, direction_from_angles, nadir_rays, orthographic_rays, perspective_rays
from streamjax.geometry.voxel_surface import VoxelSurfaceMesh, load_voxel_surfaces, prepare_voxel_surfaces
from streamjax.obs.rt_image import SensorAtmosphere, at_sensor
from streamjax.radiation.facet_rt import FacetRTLight, FacetRTMaterial, facet_rt as _facet_rt
from streamjax.radiation.raytracing import RayTracingImage, RayTracingOptics, RayTracingSampling, RayTracingScene, raytracing
from streamjax.radiation.raytracing_sampling import orthographic_camera_sampler, perspective_camera_sampler
from streamjax.radiation.voxel_rt import VoxelIllumination, VoxelOptics, VoxelScene, VoxelSurfaceOptics, voxel_radiation, voxel_rt

__all__ = [
    "FacetRTLight", "FacetRTMaterial", "RayBundle", "RayTracingImage", "RayTracingOptics", "RayTracingSampling",
    "RayTracingScene",
    "SensorAtmosphere", "VoxelIllumination", "VoxelOptics", "VoxelScene",
    "VoxelSurfaceMesh", "VoxelSurfaceOptics", "direction_from_angles", "facet_rt", "load_voxel_surfaces", "nadir_rays",
    "orthographic_rays", "perspective_rays", "prepare_voxel_surfaces",
    "orthographic_camera_sampler", "perspective_camera_sampler", "raytracing", "voxel_radiation", "voxel_rt",
]


def facet_rt(vertices, wavelength_nm, material: FacetRTMaterial, light: FacetRTLight, rays: RayBundle, *,
             sensor_atmosphere: SensorAtmosphere | None = None, settings=None, **transport_options):
    """Render one spectrum per ray from triangle vertices and a wavelength grid in nm.

    ``transport_options`` are forwarded to the facet transport kernel. An optional
    sensor atmosphere corrects the output image while preserving the geometry
    and scene diagnostics returned by that kernel.
    """
    origins, directions = rays
    result = _facet_rt(vertices, wavelength_nm, material, light, origins, directions,
                       settings=settings, **transport_options)
    if sensor_atmosphere is None:
        return result
    image = at_sensor(result.image, wavelength_nm, directions, sensor_atmosphere, settings=settings)
    return result._replace(image=image)
