// ==========================================================================
// 文件：usd_import.cpp
// 功能：stream-engine 的可选子命令 usd read：用 OpenUSD 读取场景中的 Mesh、Cube、Sphere，
//       把几何导出为 stream-engine 可用的 OBJ 文件，并生成 JSON 导入清单 usd-import.json。
// 用法：stream-engine usd read <scene.usd|usda|usdc|usdz> <输出目录>；成功时向标准输出打印
//       一行 "STREAM_ENGINE_USD<TAB><清单路径>"，返回 0；参数错误返回 2，异常返回 1。
// 主要模块：
//   1. JSON/属性工具：jsonString、jsonNumber、streamAttributes、attributesJson、stringAttribute
//   2. 数据结构：Group（同材质网格组）、Geometry（可复用几何）、Placement（放置变换）
//   3. 网格读取：readRawMesh（Mesh/Cube/Sphere）、appendGprim（按 materialBind 子集拆分）
//   4. 去重与放置：geometryHash、decompose（矩阵 → 平移/Y 旋转/均匀缩放）
//   5. 对象归并与输出：objectRoot、objectName、fileStem、writeObj
//   6. read：遍历舞台 → 归并对象 → 几何复用/放置/烘焙 → 写 OBJ 与清单
//   7. 入口：stream-engine 将 UTF-8 参数传给 runUsd
// 数据流：USD 舞台 →（轴/单位转换）→ OBJ + usd-import.json →
//         由 server.mjs 的 runUsdReader 读取并导入工程。
// 约定：输出坐标为 stream-engine 轴（Y 向上、单位 m）；Z-up 的舞台按 (x, y, z) → (x, z, -y) 转换；
//       OBJ 中顶点 y 已减去该几何的最低点 minimumY（物体落在 y=0），放置里再补回；
//       旋转角单位为度；只取最早时间码（kTime），不处理动画；
//       将受支持的 stream:* 属性去掉前缀后写入清单，同名字段优先于旧 histream:* 属性。
//       角色为 ground 的地面网格不导出，只记入清单的 skipped。
// ==========================================================================

// stream-engine usd read: reads any OpenUSD stage and writes stream-engine-ready OBJ files plus a JSON manifest.
#include "../../cli/engine_commands.h"

#include <pxr/pxr.h>
#include <pxr/base/plug/registry.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/usd/sdf/layer.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/cube.h>
#include <pxr/usd/usdGeom/imageable.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/sphere.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdGeom/tokens.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

// 匿名命名空间：本文件的全部辅助函数与 read 都在其中，入口函数在命名空间之外。
namespace {

// kFormat：清单格式版本标识；kTime：统一取最早时间码读取所有属性（不支持动画）。
constexpr const char* kFormat = "stream-usd-read-v1";
constexpr double kPi = 3.14159265358979323846;
const UsdTimeCode kTime = UsdTimeCode::EarliestTime();

// 作用：把字符串转成带引号的 JSON 字符串（转义 " \ 换行/回车/制表符与 <0x20 的控制符）。
std::string jsonString(const std::string& text)
{
    std::string result = "\"";
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') { result += '\\'; result += static_cast<char>(c); }
        else if (c == '\n') result += "\\n";
        else if (c == '\r') result += "\\r";
        else if (c == '\t') result += "\\t";
        else if (c < 0x20) { char escaped[8]; std::snprintf(escaped, sizeof escaped, "\\u%04x", c); result += escaped; }
        else result += static_cast<char>(c);
    }
    return result + "\"";
}

// 作用：把数值写成 JSON 数字，9 位有效数字；NaN/Inf 被写成 0（见 streamAttributes 的说明）。
std::string jsonNumber(double value)
{
    if (!std::isfinite(value)) return "0";
    char text[32];
    std::snprintf(text, sizeof text, "%.9g", value);
    return text;
}

// stream:* attributes in any namespace (Blender re-exports them as userProperties:stream:*).
using Attributes = std::map<std::string, std::string>;

// 作用：收集 prim 的 stream: 属性，以 histream: 兼容字段补缺；值为已序列化的 JSON 片段。
// 支持的类型：string/token/bool/int/float/double/GfVec3d（写成三元数组）；其余类型丢弃
// （见下方 DEFERRED 说明）。
Attributes streamAttributes(const UsdPrim& prim)
{
    Attributes result;
    Attributes aliases;
    for (const UsdAttribute& attribute : prim.GetAttributes()) {
        const std::string name = attribute.GetName().GetString();
        // 只接受属性开头或命名空间分隔符后的前缀，避免把 histream: 误认为 stream:。
        const auto findPrefix = [&](const char* prefix) {
            const size_t position = name.find(prefix);
            return position == 0 || (position != std::string::npos && name[position - 1] == ':')
                ? position : std::string::npos;
        };
        const size_t position = findPrefix("stream:");
        const size_t legacy = position == std::string::npos ? findPrefix("histream:") : std::string::npos;
        if (position == std::string::npos && legacy == std::string::npos) continue;
        const bool primary = position != std::string::npos;
        const std::string key = primary ? name.substr(position + 7) : name.substr(legacy + 9);
        auto& fields = primary ? result : aliases;
        VtValue value;
        if (!attribute.Get(&value, kTime)) continue;
        if (value.IsHolding<std::string>()) fields[key] = jsonString(value.UncheckedGet<std::string>());
        else if (value.IsHolding<TfToken>()) fields[key] = jsonString(value.UncheckedGet<TfToken>().GetString());
        else if (value.IsHolding<bool>()) fields[key] = value.UncheckedGet<bool>() ? "true" : "false";
        else if (value.IsHolding<int>()) fields[key] = jsonNumber(value.UncheckedGet<int>());
        else if (value.IsHolding<float>()) fields[key] = jsonNumber(value.UncheckedGet<float>());
        else if (value.IsHolding<double>()) fields[key] = jsonNumber(value.UncheckedGet<double>());
        else if (value.IsHolding<GfVec3d>()) {
            const GfVec3d v = value.UncheckedGet<GfVec3d>();
            fields[key] = "[" + jsonNumber(v[0]) + "," + jsonNumber(v[1]) + "," + jsonNumber(v[2]) + "]";
        }
        // DEFERRED[低] 错误处理: 其他类型（float3/GfVec3f、int64、double2、数组、asset 路径等）被静默丢弃，DCC 工具常把向量属性写成 float3，导致配置项悄然丢失；jsonNumber 也把 NaN/Inf 静默写成 0。理由：新增类型分支并扩展 skipped 语义属功能扩展，需与下游属性解析一起验证。
    }
    result.insert(aliases.begin(), aliases.end());
    return result;
}

// 作用：把属性表写成 JSON 对象字符串（按键名排序）。
std::string attributesJson(const Attributes& attributes)
{
    std::string result = "{";
    bool first = true;
    for (const auto& [key, value] : attributes) {
        result += (first ? "" : ",") + jsonString(key) + ":" + value;
        first = false;
    }
    return result + "}";
}

// 作用：取字符串属性的原值：去掉引号并还原 \n \t \r 与被转义的字符；
//       键不存在或值不是 JSON 字符串时返回空串。
std::string stringAttribute(const Attributes& attributes, const std::string& key)
{
    const auto found = attributes.find(key);
    if (found == attributes.end() || found->second.size() < 2 || found->second.front() != '"') return {};
    std::string text = found->second.substr(1, found->second.size() - 2);
    std::string result;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\\' && i + 1 < text.size()) {
            const char next = text[++i];
            result += next == 'n' ? '\n' : next == 't' ? '\t' : next == 'r' ? '\r' : next;
        } else result += text[i];
    }
    return result;
}

// 结构：Group——一个“网格组”，对应 OBJ 里的一个 g 段（同一网格同一材质/子集）。
// points 已变换到对象根局部坐标（stream-engine 轴、m）；counts 为每面顶点数，
// indices 为组内局部顶点序号（0 起）；colors 非空时与 points 一一对应（displayColor）。
struct Group {
    std::string name, material;
    Attributes attributes;
    std::vector<GfVec3d> points;
    std::vector<GfVec3f> colors;
    std::vector<int> counts, indices;
};

// 结构：Geometry——一个可被多个放置复用的几何（多个 Group + 对应的 OBJ 文件）。
// minimumY：全部顶点的最低 y（m），写 OBJ 时减去，使几何底面落在 y=0。
struct Geometry {
    std::string name;
    Attributes attributes;
    std::vector<Group> groups;
    double minimumY{0.0};
    std::string objFile;
};

// 结构：Placement——一次放置：引用 Geometry，平移（stream-engine 轴，m）、
// 绕 Y 旋转 rotation（度）与均匀缩放 scale（无量纲）。
struct Placement {
    size_t geometry{};
    std::string path;
    Attributes attributes;
    GfVec3d translation;
    double scale{1.0}, rotation{0.0};
};

// 作用：返回 prim 绑定材质的名称（取 prim 名而非路径）；没有绑定时返回空串。
std::string boundMaterialName(const UsdPrim& prim)
{
    const UsdShadeMaterial material = UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial();
    return material ? material.GetPrim().GetName().GetString() : std::string();
}

// Points, per-face vertex counts and indices of a mesh-like gprim in its own space.
struct RawMesh {
    VtVec3fArray points;
    VtIntArray counts, indices;
    VtVec3fArray colors;
    bool leftHanded{false};
};

// 作用：读取 Mesh / Cube / Sphere 的原始几何（prim 自身坐标系，未做变换）。
// 输出：raw（点、每面顶点数、顶点索引、可选的顶点 displayColor、左手系标记）；
//       返回 false 表示不是支持的类型或没有有效几何。
// 说明：Mesh 只在 displayColor 为 vertex 插值且数量与点数一致时才保留颜色；
//       Cube 缺省边长 2，展开为 6 个四边形；Sphere 缺省半径 1，用 16 段 × 10 环细分的四边形网格。
bool readRawMesh(const UsdPrim& prim, RawMesh& raw)
{
    if (const UsdGeomMesh mesh{prim}) {
        mesh.GetPointsAttr().Get(&raw.points, kTime);
        mesh.GetFaceVertexCountsAttr().Get(&raw.counts, kTime);
        mesh.GetFaceVertexIndicesAttr().Get(&raw.indices, kTime);
        TfToken orientation;
        mesh.GetOrientationAttr().Get(&orientation, kTime);
        raw.leftHanded = orientation == UsdGeomTokens->leftHanded;
        const UsdGeomPrimvar color = UsdGeomPrimvarsAPI(prim).GetPrimvar(TfToken("displayColor"));
        if (color && color.GetInterpolation() == UsdGeomTokens->vertex) {
            VtValue value;
            if (color.ComputeFlattened(&value, kTime) && value.IsHolding<VtVec3fArray>())
                raw.colors = value.UncheckedGet<VtVec3fArray>();
            if (raw.colors.size() != raw.points.size()) raw.colors.clear();
        }
        return !raw.points.empty() && !raw.counts.empty();
    }
    if (const UsdGeomCube cube{prim}) {
        double size = 2.0;
        cube.GetSizeAttr().Get(&size, kTime);
        const float h = static_cast<float>(size / 2.0);
        raw.points = {{-h, -h, -h}, {h, -h, -h}, {h, h, -h}, {-h, h, -h}, {-h, -h, h}, {h, -h, h}, {h, h, h}, {-h, h, h}};
        raw.counts = {4, 4, 4, 4, 4, 4};
        raw.indices = {0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 1, 2, 6, 5, 3, 0, 4, 7};
        return true;
    }
    if (const UsdGeomSphere sphere{prim}) {
        double radius = 1.0;
        sphere.GetRadiusAttr().Get(&radius, kTime);
        constexpr int kSegments = 16, kRings = 10;
        for (int ring = 0; ring <= kRings; ++ring) {
            const double polar = kPi * ring / kRings;
            for (int segment = 0; segment < kSegments; ++segment) {
                const double azimuth = 2.0 * kPi * segment / kSegments;
                raw.points.push_back(GfVec3f(static_cast<float>(radius * std::sin(polar) * std::cos(azimuth)),
                    static_cast<float>(radius * std::cos(polar)), static_cast<float>(radius * std::sin(polar) * std::sin(azimuth))));
            }
        }
        for (int ring = 0; ring < kRings; ++ring) {
            // DEFERRED[低] 数值: 两极处 ring=0 与 ring=kRings 的 16 个点完全重合，生成的首末两圈四边形都退化（三角化后有零面积三角形）；下游若按面积归一化法向或做面元面积加权（FacetRT/体元化）可能出现除零/NaN。理由：改用单顶点三角扇会改变网格拓扑、面数与导出结果，需单独评估。
            for (int segment = 0; segment < kSegments; ++segment) {
                const int a = ring * kSegments + segment, b = ring * kSegments + (segment + 1) % kSegments;
                raw.counts.push_back(4);
                for (const int index : {a, b, b + kSegments, a + kSegments}) raw.indices.push_back(index);
            }
        }
        return true;
    }
    return false;
}

// Splits a gprim by its materialBind GeomSubsets and appends the parts, transformed by toRoot.
// 输入：toRoot——把该 gprim 点变换到对象根局部坐标（含轴/单位转换）的矩阵；
// 输出：向 groups 追加若干 Group（基础网格一组，每个 materialBind 子集再各一组）。
// 步骤：1 累计各面在索引数组中的起点（索引数组与面数不一致则放弃该 gprim）；
//       2 把子集中的面划到各自的部分；3 判断是否需要反转绕序；
//       4 逐部分收集用到的顶点（remap 重编号）、变换并保存。
void appendGprim(const UsdPrim& prim, const GfMatrix4d& toRoot, std::vector<Group>& groups)
{
    RawMesh raw;
    if (!readRawMesh(prim, raw)) return;
    const Attributes attributes = streamAttributes(prim);
    std::string baseName = stringAttribute(attributes, "sourceName");
    if (baseName.empty()) baseName = prim.GetName().GetString();

    std::vector<size_t> faceStart(raw.counts.size() + 1, 0);
    for (size_t face = 0; face < raw.counts.size(); ++face) {
        const int count = raw.counts[face];
        if (count < 0 || static_cast<size_t>(count) > raw.indices.size() - faceStart[face]) return;
        faceStart[face + 1] = faceStart[face] + static_cast<size_t>(count);
    }

    std::vector<int> faceGroup(raw.counts.size(), 0);
    std::vector<std::pair<std::string, std::string>> parts{{baseName, boundMaterialName(prim)}};
    if (prim.IsA<UsdGeomMesh>()) {
        const auto subsets = UsdGeomSubset::GetGeomSubsets(UsdGeomImageable(prim), UsdGeomTokens->face, TfToken("materialBind"));
        for (const UsdGeomSubset& subset : subsets) {
            VtIntArray faces;
            subset.GetIndicesAttr().Get(&faces, kTime);
            const int part = static_cast<int>(parts.size());
            parts.push_back({baseName + "_" + subset.GetPrim().GetName().GetString(), boundMaterialName(subset.GetPrim())});
            for (const int face : faces) if (face >= 0 && static_cast<size_t>(face) < faceGroup.size()) faceGroup[face] = part;
        }
    }
    // 步骤 3：左手系网格与镜像变换（行列式 < 0）各翻转一次绕序，两者同时出现则抵消；
    //         需要翻转时保持第一个顶点不动，其余顶点倒序。
    const bool reverse = raw.leftHanded != (toRoot.GetDeterminant3() < 0.0);
    // 步骤 4：逐部分重建面：remap 把原始顶点号映射到该组内的新顶点号（处理完后复位为 -1）。
    std::vector<int> remap(raw.points.size(), -1);
    for (size_t part = 0; part < parts.size(); ++part) {
        Group group;
        group.name = parts[part].first;
        group.material = parts[part].second;
        group.attributes = attributes;
        std::vector<int> used;
        for (size_t face = 0; face < raw.counts.size(); ++face) {
            if (faceGroup[face] != static_cast<int>(part) || raw.counts[face] < 3) continue;
            std::vector<int> corners;
            for (size_t corner = faceStart[face]; corner < faceStart[face + 1]; ++corner) {
                const int source = raw.indices[corner];
                if (source < 0 || static_cast<size_t>(source) >= raw.points.size()) { corners.clear(); break; }
                if (remap[source] < 0) { remap[source] = static_cast<int>(used.size()); used.push_back(source); }
                corners.push_back(remap[source]);
            }
            if (corners.size() < 3) continue;
            if (reverse) std::reverse(corners.begin() + 1, corners.end());
            group.counts.push_back(static_cast<int>(corners.size()));
            group.indices.insert(group.indices.end(), corners.begin(), corners.end());
        }
        for (const int source : used) {
            group.points.push_back(toRoot.Transform(GfVec3d(raw.points[source])));
            if (!raw.colors.empty()) group.colors.push_back(raw.colors[source]);
            remap[source] = -1;
        }
        if (!group.counts.empty()) groups.push_back(std::move(group));
    }
}

// 作用：按组逐项异或、乘常数得到 64 位几何复用键，不另做逐元素相等检查。
// 输入：组名、材质名、面拓扑和顶点坐标（量化到 1e-5 m）；不含顶点颜色和 stream:* 属性
//       （这一局限见 read 中的 DEFERRED 说明）。
uint64_t geometryHash(const std::vector<Group>& groups)
{
    uint64_t hash = 1469598103934665603ULL;
    // 每次混入一个数值；整数与量化坐标按整个 64 位值处理，不按字节拆分。
    const auto mix = [&](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
    for (const Group& group : groups) {
        for (const char c : group.name + "|" + group.material) mix(static_cast<unsigned char>(c));
        for (const int value : group.counts) mix(static_cast<uint64_t>(value));
        for (const int value : group.indices) mix(static_cast<uint64_t>(value));
        for (const GfVec3d& point : group.points)
            for (int axis = 0; axis < 3; ++axis) mix(static_cast<uint64_t>(std::llround(point[axis] * 1e5)));
    }
    return hash;
}

// 作用：decompose——把 4×4 变换（行向量约定，stream-engine 轴）分解成放置参数。
// 输出：placement 的 translation（取第 4 行）、scale、rotation（度）；
//       变换若含倾斜、镜像（行列式 ≤ 0）、非均匀缩放或非 Y 轴旋转则返回 false，
//       调用方此时改为把变换烘焙进单独的 OBJ。容差为 1e-4×scale。
// stream-engine placements are translate * rotateY * uniform scale.
bool decompose(const GfMatrix4d& matrix, Placement& placement)
{
    const GfVec3d rows[3] = {GfVec3d(matrix[0][0], matrix[0][1], matrix[0][2]),
                             GfVec3d(matrix[1][0], matrix[1][1], matrix[1][2]),
                             GfVec3d(matrix[2][0], matrix[2][1], matrix[2][2])};
    const double scale = rows[0].GetLength();
    if (!(scale > 1e-9) || matrix.GetDeterminant3() <= 0.0) return false;
    const double tolerance = 1e-4 * scale;
    // DEFERRED[低] Bug: 只检查三行长度相等、X/Z 行水平、Y 行竖直，未检查 rows[0]·rows[2]≈0；水平面内的剪切变换（X、Z 轴不正交但等长）会通过检查并被当作“旋转+均匀缩放”，导出的放置丢失剪切而几何变形。理由：正交性检查需引入新容差常量，且会拒绝此前可导出的剪切变换，属数值/行为变更。
    if (std::abs(rows[1].GetLength() - scale) > tolerance || std::abs(rows[2].GetLength() - scale) > tolerance) return false;
    if (rows[1][1] <= 0.0 || std::abs(rows[0][1]) > tolerance || std::abs(rows[2][1]) > tolerance
        || std::abs(rows[1][0]) > tolerance || std::abs(rows[1][2]) > tolerance) return false;
    // USD rotateY(a) maps +X to (cos a, 0, -sin a); stream-engine rotation is -a.
    const double angle = std::atan2(-rows[0][2], rows[0][0]);
    placement.translation = GfVec3d(matrix[3][0], matrix[3][1], matrix[3][2]);
    placement.scale = scale;
    placement.rotation = -angle * 180.0 / kPi;
    return true;
}

// 作用：确定 gprim 所属“对象”的根 prim：
//   1) 若祖先中有实例（instance）则取最近的那个实例；
//   2) 否则取其父 prim（要求是 Xformable，且不是伪根/defaultPrim）；
//   3) 都不满足时 gprim 自己就是对象根。
UsdPrim objectRoot(const UsdPrim& gprim, const UsdPrim& defaultPrim)
{
    for (UsdPrim prim = gprim.GetParent(); prim && !prim.IsPseudoRoot(); prim = prim.GetParent())
        if (prim.IsInstance()) return prim;
    const UsdPrim parent = gprim.GetParent();
    if (!parent || parent.IsPseudoRoot() || parent == defaultPrim || !parent.IsA<UsdGeomXformable>()) return gprim;
    return parent;
}

// 作用：决定几何名称：优先用 stream:objectName，否则用 prim 名并去掉 _001 这类数字后缀。
std::string objectName(const UsdPrim& root, const Attributes& attributes)
{
    std::string name = stringAttribute(attributes, "objectName");
    if (!name.empty()) return name;
    name = root.GetName().GetString();
    // Duplicated Blender objects carry numeric suffixes (Tree_001).
    const std::string stripped = std::regex_replace(name, std::regex("_[0-9]+$"), "");
    return stripped.empty() ? name : stripped;
}

// 作用：由名称生成不重名的 OBJ 文件主干名：非字母数字/下划线/连字符的字符换成 _，
//       重名时追加 _1、_2……；空名用 "object"。
std::string fileStem(const std::string& name, std::set<std::string>& used)
{
    std::string stem;
    for (const unsigned char c : name) stem += (std::isalnum(c) || c == '_' || c == '-') ? static_cast<char>(c) : '_';
    if (stem.empty()) stem = "object";
    std::string candidate = stem;
    for (int suffix = 1; used.count(candidate); ++suffix) candidate = stem + "_" + std::to_string(suffix);
    used.insert(candidate);
    return candidate;
}

// 作用：把一个 Geometry 写成 OBJ。每个 Group 写一个 g 段；顶点 y 减去 minimumY；
//       有颜色时用扩展写法 "v x y z r g b"；面索引 1 起，跨组累加偏移 base。
void writeObj(const std::filesystem::path& path, const Geometry& geometry, const std::string& source)
{
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.u8string());
    out << "# Stream Studio import from OpenUSD: " << source << "\n";
    size_t base = 1;
    char line[160];
    for (const Group& group : geometry.groups) {
        std::string name = group.name;
        for (char& c : name) if (std::isspace(static_cast<unsigned char>(c))) c = '_';
        out << "g " << (name.empty() ? "mesh" : name) << "\n";
        for (size_t i = 0; i < group.points.size(); ++i) {
            const GfVec3d& p = group.points[i];
            // DEFERRED[低] 错误处理: 未检查坐标是否有限，USD 中的 NaN/Inf 点（或 minimumY 异常）会以 "nan"/"inf" 写入 OBJ，下游 OBJ 加载器解析失败或产生 NaN 包围盒。理由：剔除/报错非有限点会改变生成的面与包围盒（输出结果），需先确认期望行为。
            if (group.colors.empty())
                std::snprintf(line, sizeof line, "v %.9g %.9g %.9g\n", p[0], p[1] - geometry.minimumY, p[2]);
            else
                std::snprintf(line, sizeof line, "v %.9g %.9g %.9g %.6g %.6g %.6g\n", p[0], p[1] - geometry.minimumY, p[2],
                              group.colors[i][0], group.colors[i][1], group.colors[i][2]);
            out << line;
        }
        size_t corner = 0;
        for (const int count : group.counts) {
            out << 'f';
            for (int k = 0; k < count; ++k) out << ' ' << base + group.indices[corner++];
            out << '\n';
        }
        base += group.points.size();
    }
    if (!out) throw std::runtime_error("cannot write " + path.u8string());
}

// 模块：read——工具主流程。输入：USD 文件路径 input、输出目录；输出：若干 .obj 与 usd-import.json。
// 步骤：1 打开舞台；2 建立轴/单位转换矩阵；3 读取层级自定义数据 stream；
//       4 遍历舞台，筛出几何并按对象归并；5 逐对象构建几何（实例/哈希复用）；
//       6 求放置，不能分解时烘焙变换；7 写 OBJ；8 写清单并打印 STREAM_ENGINE_USD 行。
//       失败时抛出异常，由入口函数捕获。
int read(const std::string& input, const std::filesystem::path& outputDirectory)
{
    const UsdStageRefPtr stage = UsdStage::Open(input);
    if (!stage) throw std::runtime_error("cannot open USD stage: " + input);
    std::filesystem::create_directories(outputDirectory);

    // 步骤 2：转换矩阵 convert：Z-up 转为 Y-up，并乘以每单位米数（metersPerUnit ≤ 0 时按 1 处理）。
    const TfToken upAxis = UsdGeomGetStageUpAxis(stage);
    const double metersPerUnit = UsdGeomGetStageMetersPerUnit(stage);
    // Row-vector conversion into stream-engine axes (Y-up, metres): Z-up (x, y, z) -> (x, z, -y).
    // DEFERRED[低] 物理: Z-up 转换把 USD +Y 映射为 stream-engine -Z，而清单把 translation[0]/[2] 分别标为 north/east（scene.cpp 约定 +X 北、+Z 东）；对常见 Z-up 约定（+X 东、+Y 北，如 Blender 顶视图/GIS），导出的场景相对真实方位旋转 90°/镜像方位，太阳方位角与建筑朝向不一致。理由：修改方位映射会改变导出场景朝向，需先明确并文档化轴约定或提供可配置旋转。
    GfMatrix4d convert(1.0);
    if (upAxis == UsdGeomTokens->z) {
        convert.Set(1, 0, 0, 0,
                    0, 0, -1, 0,
                    0, 1, 0, 0,
                    0, 0, 0, 1);
    }
    GfMatrix4d units(1.0);
    units.SetScale(metersPerUnit > 0.0 ? metersPerUnit : 1.0);
    convert = convert * units;
    const GfMatrix4d convertInverse = convert.GetInverse();

    // 步骤 3：读取根层 customLayerData["stream"] 中的 project（工程 JSON 字符串）与 format，
    //         原样放进清单供前端恢复工程设置。
    std::string projectJson, layerFormat;
    const VtDictionary layerData = stage->GetRootLayer()->GetCustomLayerData();
    const VtValue* entry = layerData.GetValueAtPath("stream");
    if (!entry || !entry->IsHolding<VtDictionary>()) entry = layerData.GetValueAtPath("histream");
    if (entry && entry->IsHolding<VtDictionary>()) {
        const VtDictionary& data = entry->UncheckedGet<VtDictionary>();
        if (const auto found = data.find("project"); found != data.end() && found->second.IsHolding<std::string>())
            projectJson = found->second.UncheckedGet<std::string>();
        if (const auto found = data.find("format"); found != data.end() && found->second.IsHolding<std::string>())
            layerFormat = found->second.UncheckedGet<std::string>();
    }

    // 步骤 4：遍历舞台（含实例代理）：跳过 guide/proxy 用途与不可见的子树；只取 Mesh/Cube/Sphere；
    //         角色为 ground 的（stream:role，或 defaultPrim 下名为 ground 的根 prim）记入 skipped；
    //         其余按 objectRoot 归并为 Object。
    const UsdPrim defaultPrim = stage->GetDefaultPrim();
    UsdGeomXformCache cache(kTime);
    std::vector<std::string> skipped;
    struct Object { UsdPrim root; std::vector<UsdPrim> gprims; };
    std::vector<Object> objects;
    std::unordered_map<std::string, size_t> objectIndex;

    UsdPrimRange range = stage->Traverse(UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const UsdPrim prim = *it;
        const UsdGeomImageable imageable(prim);
        if (imageable) {
            TfToken purpose;
            imageable.GetPurposeAttr().Get(&purpose, kTime);
            if (purpose == UsdGeomTokens->guide || purpose == UsdGeomTokens->proxy) { it.PruneChildren(); continue; }
            TfToken visibility;
            imageable.GetVisibilityAttr().Get(&visibility, kTime);
            if (visibility == UsdGeomTokens->invisible) { it.PruneChildren(); continue; }
        }
        if (!prim.IsA<UsdGeomMesh>() && !prim.IsA<UsdGeomCube>() && !prim.IsA<UsdGeomSphere>()) continue;
        const UsdPrim root = objectRoot(prim, defaultPrim);
        const Attributes rootAttributes = streamAttributes(root);
        const bool ground = stringAttribute(rootAttributes, "role") == "ground"
            || stringAttribute(streamAttributes(prim), "role") == "ground"
            || (root == prim && prim.GetParent() == defaultPrim && TfStringToLower(prim.GetName().GetString()) == "ground");
        if (ground) { skipped.push_back(prim.GetPath().GetString() + ": ground surface"); continue; }
        const std::string key = root.GetPath().GetString();
        const auto [found, inserted] = objectIndex.emplace(key, objects.size());
        if (inserted) objects.push_back({root, {}});
        objects[found->second].gprims.push_back(prim);
    }

    // 步骤 5：逐对象构建几何。同一实例原型（prototype）共用一份几何；
    //         非实例对象按 geometryHash 去重；几何坐标为相对对象根、已转 stream-engine 轴的局部坐标。
    std::vector<Geometry> geometries;
    std::vector<Placement> placements;
    std::unordered_map<std::string, size_t> prototypeGeometry;
    std::unordered_map<uint64_t, size_t> hashedGeometry;
    for (const Object& object : objects) {
        const GfMatrix4d rootToWorld = cache.GetLocalToWorldTransform(object.root);
        const GfMatrix4d rootInverse = rootToWorld.GetInverse();
        const Attributes attributes = streamAttributes(object.root);
        const std::string prototypeKey = object.root.IsInstance()
            ? object.root.GetPrototype().GetPath().GetString() : std::string();

        size_t geometryIndex = geometries.size();
        Geometry built;
        bool reuse = false;
        if (!prototypeKey.empty()) {
            if (const auto found = prototypeGeometry.find(prototypeKey); found != prototypeGeometry.end()) {
                geometryIndex = found->second;
                reuse = true;
            }
        }
        if (!reuse) {
            for (const UsdPrim& gprim : object.gprims)
                appendGprim(gprim, cache.GetLocalToWorldTransform(gprim) * rootInverse * convert, built.groups);
            if (built.groups.empty()) continue;
            if (prototypeKey.empty()) {
                // DEFERRED[中] Bug: 仅凭 64 位哈希判定几何相同，未做逐元素比较；且哈希只包含组名/材质/拓扑/坐标，不包含 gprim 上的 stream:* 属性（如光谱/类型绑定）以及几何对象名，两个网格相同但属性不同的对象会被合并，后者沿用前者的名称与属性（错误材质）。理由：本轮明确禁止改此 64 位哈希去重（需改比较逻辑与性能权衡）。
                const uint64_t hash = geometryHash(built.groups);
                if (const auto found = hashedGeometry.find(hash); found != hashedGeometry.end()) {
                    geometryIndex = found->second;
                    reuse = true;
                } else hashedGeometry[hash] = geometryIndex;
            } else prototypeGeometry[prototypeKey] = geometryIndex;
        }
        if (!reuse) {
            built.name = objectName(object.root, attributes);
            built.attributes = attributes;
            built.minimumY = std::numeric_limits<double>::infinity();
            for (const Group& group : built.groups)
                for (const GfVec3d& point : group.points) built.minimumY = std::min(built.minimumY, point[1]);
            geometries.push_back(std::move(built));
        }

        // 步骤 6：对象根 → 世界的变换（stream-engine 轴下）；先平移 minimumY 补回 OBJ 里减去的底面高度，
        //         再尝试分解为 平移/绕 Y 旋转/均匀缩放；失败则走下面的烘焙分支。
        const GfMatrix4d local = convertInverse * rootToWorld * convert;
        GfMatrix4d grounded(1.0);
        grounded.SetTranslate(GfVec3d(0.0, geometries[geometryIndex].minimumY, 0.0));
        Placement placement;
        placement.path = object.root.GetPath().GetString();
        placement.attributes = attributes;
        if (decompose(grounded * local, placement)) {
            placement.geometry = geometryIndex;
            placements.push_back(std::move(placement));
            continue;
        }
        // Tilted, mirrored or non-uniformly scaled: bake the transform into a dedicated OBJ.
        // DEFERRED[低] 性能: 若该对象的原始几何是本轮刚新建的（非复用），它仍留在 geometries 中并被写成 OBJ、列入清单，但没有任何 placement 引用，产生孤立文件并使场景加载重复解析。理由：改写复用/清理逻辑会改变输出文件集合与清单，需要回归验证。
        Geometry baked;
        baked.name = geometries[geometryIndex].name;
        baked.attributes = geometries[geometryIndex].attributes;
        baked.groups = geometries[geometryIndex].groups;
        GfVec3d minimum(std::numeric_limits<double>::infinity()), maximum(-std::numeric_limits<double>::infinity());
        const bool mirrored = local.GetDeterminant3() < 0.0;
        for (Group& group : baked.groups) {
            for (GfVec3d& point : group.points) {
                point = local.Transform(point);
                for (int axis = 0; axis < 3; ++axis) {
                    minimum[axis] = std::min(minimum[axis], point[axis]);
                    maximum[axis] = std::max(maximum[axis], point[axis]);
                }
            }
            if (mirrored) {
                size_t corner = 0;
                for (const int count : group.counts) {
                    std::reverse(group.indices.begin() + corner + 1, group.indices.begin() + corner + count);
                    corner += count;
                }
            }
        }
        const GfVec3d anchor((minimum[0] + maximum[0]) / 2.0, minimum[1], (minimum[2] + maximum[2]) / 2.0);
        for (Group& group : baked.groups)
            for (GfVec3d& point : group.points) point = GfVec3d(point[0] - anchor[0], point[1], point[2] - anchor[2]);
        baked.minimumY = minimum[1];
        placement.geometry = geometries.size();
        placement.translation = anchor;
        placement.scale = 1.0;
        placement.rotation = 0.0;
        geometries.push_back(std::move(baked));
        placements.push_back(std::move(placement));
    }

    // 步骤 7：为每个几何生成不重名的文件名并写 OBJ。
    std::set<std::string> usedStems;
    for (Geometry& geometry : geometries) {
        const std::filesystem::path objPath =
            outputDirectory / std::filesystem::u8path(fileStem(geometry.name, usedStems) + ".obj");
        geometry.objFile = objPath.u8string();
        writeObj(objPath, geometry, input);
    }

    // 步骤 8：拼装 usd-import.json：format/source/upAxis/metersPerUnit/stream，
    //         geometries（含各网格组的材质、面数、属性）、placements（north/y/east/scale/rotation）、
    //         skipped；字段 north、east 对应 translation[0]、translation[2]（轴约定见 DEFERRED 说明）。
    std::ostringstream json;
    json << "{\"format\":" << jsonString(kFormat) << ",\"source\":" << jsonString(input)
         << ",\"upAxis\":" << jsonString(upAxis.GetString()) << ",\"metersPerUnit\":" << jsonNumber(metersPerUnit)
         << ",\"stream\":";
    if (projectJson.empty()) json << "null";
    else json << "{\"format\":" << jsonString(layerFormat) << ",\"project\":" << jsonString(projectJson) << "}";
    json << ",\"geometries\":[";
    for (size_t index = 0; index < geometries.size(); ++index) {
        const Geometry& geometry = geometries[index];
        size_t faces = 0;
        json << (index ? "," : "") << "{\"id\":" << index << ",\"name\":" << jsonString(geometry.name)
             << ",\"objFile\":" << jsonString(geometry.objFile) << ",\"attributes\":" << attributesJson(geometry.attributes)
             << ",\"meshes\":[";
        for (size_t g = 0; g < geometry.groups.size(); ++g) {
            const Group& group = geometry.groups[g];
            std::string name = group.name;
            for (char& c : name) if (std::isspace(static_cast<unsigned char>(c))) c = '_';
            json << (g ? "," : "") << "{\"group\":" << jsonString(name.empty() ? "mesh" : name)
                 << ",\"material\":" << jsonString(group.material) << ",\"faces\":" << group.counts.size()
                 << ",\"attributes\":" << attributesJson(group.attributes) << "}";
            faces += group.counts.size();
        }
        json << "],\"faces\":" << faces << "}";
    }
    json << "],\"placements\":[";
    for (size_t index = 0; index < placements.size(); ++index) {
        const Placement& placement = placements[index];
        json << (index ? "," : "") << "{\"geometry\":" << placement.geometry << ",\"path\":" << jsonString(placement.path)
             << ",\"north\":" << jsonNumber(placement.translation[0]) << ",\"y\":" << jsonNumber(placement.translation[1])
             << ",\"east\":" << jsonNumber(placement.translation[2]) << ",\"scale\":" << jsonNumber(placement.scale)
             << ",\"rotation\":" << jsonNumber(placement.rotation)
             << ",\"attributes\":" << attributesJson(placement.attributes) << "}";
    }
    json << "],\"skipped\":[";
    for (size_t index = 0; index < skipped.size(); ++index) json << (index ? "," : "") << jsonString(skipped[index]);
    json << "]}";

    const std::filesystem::path manifest = outputDirectory / "usd-import.json";
    std::ofstream out(manifest, std::ios::binary);
    out << json.str() << '\n';
    if (!out) throw std::runtime_error("cannot write " + manifest.u8string());
    std::cout << "STREAM_ENGINE_USD\t" << manifest.u8string() << std::endl;
    return 0;
}

}

// 校验 read 的输入和输出参数，再从运行目录注册 USD 插件；用法错误返回 2，读取或写出异常返回 1。
int stream_engine::runUsd(const std::vector<std::string>& args, const std::filesystem::path& runtimeDirectory)
{
    if (args.size() != 3 || args[0] != "read") {
        std::cerr << "Usage: stream-engine usd read <scene.usd|usda|usdc|usdz> <output-directory>\n";
        return 2;
    }
    try {
        const auto plugins = runtimeDirectory / "usd" / "*" / "resources" / "plugInfo.json";
        PlugRegistry::GetInstance().RegisterPlugins(plugins.generic_u8string());
        return read(args[1], std::filesystem::u8path(args[2]));
    } catch (const std::exception& error) {
        std::cerr << "stream-engine usd: " << error.what() << '\n';
        return 1;
    }
}
