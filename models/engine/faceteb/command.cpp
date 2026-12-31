// ==========================================================================
// 文件：command.cpp（faceteb）
// 功能：实现 FacetEB “命令”阶段，并在 runEB 中调用 FacetEB 核心求解器。
// 主要模块：
//   1. Command::create：要求 pipelineReady，置 commandReady
//   2. Command::runEB：调用 runFacetEBCore，保存退出码到 FacetebIO::exitCode
//   3. Command::destroy：commandReady = false
// 数据流：inputPath / shaderDirectory / outputPath（FacetebIO）→ runFacetEBCore → exitCode；
//   Engine::run 之后直接读取 exitCode 作为进程退出码。
// 约定：退出码 0 = 全部收敛；1 = 失败或中断；3 = CPU/GPU 能量审计不一致；
//   收敛策略另有警告（2）和中止（6）两种结果，取值见共享引擎协议。
// ==========================================================================

#include "command.h"

#include "../shared/physics/facetrtcore.h"

namespace faceteb_model {

// 作用：命令阶段；前置条件 pipelineReady，否则返回 false；成功时置 commandReady。
bool Command::create(std::shared_ptr<FacetebIO>& modelio)
{
    if (!modelio || !modelio->pipelineReady) {
        return false;
    }
    modelio->commandReady = true;
    return true;
}

// 作用：运行 FacetEB 全流程（读取工程、辐射与能量平衡迭代、写结果）。
// 输入：modelio 的 inputPath（工程文件）、shaderDirectory（着色器目录）、outputPath（可为空）。
// 输出：命令未就绪时直接返回 false，不写退出码；否则原样保存核心退出码，仅 0 返回 true。
bool Command::runEB(std::shared_ptr<FacetebIO>& modelio)
{
    if (!modelio || !modelio->commandReady) {
        return false;
    }
    modelio->exitCode = runFacetEBCore(modelio->inputPath, modelio->shaderDirectory,
                                      modelio->outputPath);
    return modelio->exitCode == 0;
}

// 作用：撤销命令阶段标志（modelio 为空时忽略）；不清除 exitCode。
void Command::destroy(std::shared_ptr<FacetebIO>& modelio)
{
    if (modelio) {
        modelio->commandReady = false;
    }
}

} // namespace faceteb_model
