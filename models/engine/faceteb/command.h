// ==========================================================================
// 文件：command.h（faceteb）
// 功能：FacetEB 后端“命令”阶段的接口声明，并提供实际运行入口 runEB。
// 主要模块：
//   1. faceteb_model::Command：create / runEB / destroy
// 数据流：Faceteb::create 末尾调用 create；Faceteb::run 调用 runEB，runEB 转调
//   runFacetEBCore 并把退出码写入 FacetebIO::exitCode。
// 与其他文件的关系：实现见 command.cpp；求解入口在 shared/physics/facetrtcore.cpp。
// ==========================================================================

#pragma once

#include <memory>

#include "facetebio.h"

namespace faceteb_model {

// 类：Command —— “命令”阶段；runEB 是 FacetEB 真正执行计算的唯一入口。
class Command {
public:
    // 管线阶段就绪后允许执行求解。
    bool create(std::shared_ptr<FacetebIO>& modelio);
    // 保存核心的完整退出码，仅成功收敛时返回 true。
    bool runEB(std::shared_ptr<FacetebIO>& modelio);
    // 禁止再次执行，保留上次结果码供 Engine 查询。
    void destroy(std::shared_ptr<FacetebIO>& modelio);
};

} // namespace faceteb_model
