// ==========================================================================
// 文件：command.h（facetrt）
// 功能：FacetRT 后端“命令”阶段的接口声明，并提供实际运行入口 runRT。
// 主要模块：
//   1. facetrt_model::Command：create / runRT / destroy
// 数据流：Facetrt::create 末尾调用 create；Facetrt::run 调用 runRT，runRT 转调 runFacetRTCore。
// 与其他文件的关系：求解入口在 shared/physics/facetrtcore.cpp；与 runEB 不同，runRT 不保留退出码。
// ==========================================================================

#pragma once

#include <memory>

#include "facetrtio.h"

namespace facetrt_model {

// 类：Command —— “命令”阶段；runRT 是 FacetRT 真正执行计算的唯一入口。
class Command {
public:
    // 管线阶段就绪后允许执行辐射传输。
    bool create(std::shared_ptr<FacetrtIO>& modelio);
    // 将核心退出码转换为成功与否，不区分各类失败。
    bool runRT(std::shared_ptr<FacetrtIO>& modelio);
    // 只清除 commandReady，阻止未经重新创建的调用。
    void destroy(std::shared_ptr<FacetrtIO>& modelio);
};

} // namespace facetrt_model
