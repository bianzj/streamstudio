#include "host_scene.h"

#include "../shared/histream/compo.h"
#include "../shared/geometry/geometry.h"
#include "../shared/geometry/scene.h"
#include "../shared/geometry/voxelflags.h"
#include "../shared/geometry/voxelmerge_stats.h"

#include <stdexcept>

namespace histream::voxelrt {

void prepareHostScene(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelrtIO>& scene, Geometry& geometry)
{
    if (!input || !input->m_pVoxelrtXml || !scene)
        throw std::invalid_argument("VoxelRT host preparation requires a parsed project and a scene");

    input->readDefined(scene->m_defined);
    if (!Compo().createCompOptical(input, scene)) throw std::runtime_error("VoxelRT could not prepare material optics");

    const auto& project = *input->m_pVoxelrtXml;
    const auto& sensor = project.sensorxml;
    const auto& settings = project.settingxml;
    scene->n_wave = sensor.waves.size();
    scene->n_angle = sensor.viewAngles.size();
    scene->isTemperature = sensor.isTemperature;
    scene->isDisplay = sensor.isDisplay;
    scene->isAlbedo = sensor.isAlbedo;
    scene->isImage = sensor.isImage;
    scene->isRadiationProcess = sensor.isRadiationProcess;
    scene->imageSize = sensor.resolution;
    scene->maxDepth = settings.maxDepth;
    scene->n_sample = settings.n_sample;
    scene->heterogeneousVoxel = settings.heterogeneousVoxel;
    scene->periodicNeighborCount = settings.periodicNeighborCount;
    scene->skyAngularModel = settings.skyAngularModel;  // 2026-12-09 方法选项（决定 #5）
    scene->skyboxEnabled = settings.skyboxEnabled;
    scene->acceleratedRadiationSolver = settings.acceleratedRadiationSolver;
    scene->collisionOrders = settings.voxelCollisionOrders;
    scene->voxelFlags = voxelflags::resolve(settings.voxelDirectionRotation, settings.voxelDirectionRotationBlock,
        settings.voxelEmptySkip, settings.voxelProxyGeometry);

    // Voxelization uses heterogeneousVoxel while extracting the Hex parameters.
    if (!Scene().createPrimObjScene(input, scene)) throw std::runtime_error("VoxelRT could not prepare scene voxels");
    voxelmerge::report(scene, "VoxelRT");
    if (!geometry.createGeometry(input, scene)) throw std::runtime_error("VoxelRT could not prepare camera geometry");

    scene->definedDir = project.definedDir;
    scene->projectDir = project.projectDir;
}

} // namespace histream::voxelrt
