// ==========================================================================
// 文件：raytracing_host_scene.h
// 功能：把 RayTracing 的 RaytracingIO（OBJ 网格 + 实例）转换为主动传感器共用的 CPU 射线场景输入
//   （rayscene::Input：局部三角形、实例变换、地面标记）。meshId 0 为背景（地面/DEM）。
// 调用方：raytracing_lidar.cpp、raytracing_mmwave.cpp。
// ==========================================================================

#pragma once

#include "raytracingio.h"
#include "../shared/physics/ray_scene.h"

namespace histream::raytracing {

// 保持轴序，将 GLM 顶点转换为主机射线场景坐标。
inline Vector3 hostVector(const glm::vec3& v) { return {v.x, v.y, v.z}; }

// 按行提取 GLM 矩阵的前三行，保留实例仿射变换的平移列。
inline AffineTransform hostAffine(const glm::mat4& matrix)
{
    AffineTransform result;
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column) result.rows[row][column] = matrix[column][row];
    return result;
}

// 导出局部三角形与实例变换，约定第零个网格是地面或 DEM。
inline rayscene::Input hostRayScene(const RaytracingIO& io)
{
    rayscene::Input scene;
    scene.sizeNorth = io.sceneSize.x;
    scene.sizeEast = io.sceneSize.y;
    const auto& meshes = io.m_meshio->objMeshes;
    scene.meshes.reserve(meshes.size());
    scene.ground.assign(meshes.size(), 0);
    if (!meshes.empty()) scene.ground[0] = 1;
    for (const auto& mesh : meshes) {
        auto& triangles = scene.meshes.emplace_back();
        triangles.reserve(mesh.indices.size() / 3);
        for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3)
            triangles.push_back({{hostVector(mesh.vertices.at(mesh.indices[i]).pos), hostVector(mesh.vertices.at(mesh.indices[i + 1]).pos),
                                  hostVector(mesh.vertices.at(mesh.indices[i + 2]).pos)}});
    }
    for (const auto& source : io.m_instanceio->instances) {
        if (source.meshId < 0 || static_cast<std::size_t>(source.meshId) >= scene.meshes.size()) continue;
        scene.instances.push_back({static_cast<std::size_t>(source.meshId), hostAffine(source.object2worldMatrix),
                                   hostAffine(source.world2objectMatrix)});
    }
    return scene;
}

}  // namespace histream::raytracing
