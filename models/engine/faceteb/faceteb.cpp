// ==========================================================================
// 文件：faceteb.cpp
// 功能：实现 FacetEB 后端门面 Faceteb：按阶段校验并转发到 Buffer/Descriptor/Pipeline/Command。
// 主要模块：
//   1. Faceteb::Faceteb：创建四个阶段对象
//   2. Faceteb::setup：校验输入路径与着色器目录非空
//   3. Faceteb::upload：要求 setup 已完成
//   4. Faceteb::create：依次校验缓冲区、描述符、管线、命令阶段（任一失败即短路返回 false）
//   5. Faceteb::run：转发到 Command::runEB（真正执行 runFacetEBCore）
//   6. Faceteb::destroy：按创建的逆序撤销各阶段标志
// 数据流：状态与退出码均保存在 FacetebIO（facetebio.h），不在本类内部保存。
// 说明：除 run 外各阶段只维护布尔标志；是否初始化 Vulkan 由共享求解核心在运行时决定。
// ==========================================================================

#include "faceteb.h"

#include "buffer.h"
#include "command.h"
#include "descriptor.h"
#include "pipeline.h"

// 作用：构造四个阶段子对象（均无状态，状态存放于 FacetebIO）。
Faceteb::Faceteb()
{
    m_pBuffer = std::make_shared<faceteb_model::Buffer>();
    m_pDescriptor = std::make_shared<faceteb_model::Descriptor>();
    m_pPipeline = std::make_shared<faceteb_model::Pipeline>();
    m_pCommand = std::make_shared<faceteb_model::Command>();
}

// 作用：只检查输入路径和着色器目录字符串非空；输出路径可留给核心按工程设置解析。
bool Faceteb::setup(std::shared_ptr<FacetebIO>& modelio)
{
    if (!modelio || modelio->inputPath.empty() || modelio->shaderDirectory.empty()) {
        return false;
    }
    modelio->setupReady = true;
    return true;
}

// 作用：upload 阶段；前置条件 setupReady。工程数据实际在 run 内由核心读取，这里只置标志。
bool Faceteb::upload(std::shared_ptr<FacetebIO>& modelio)
{
    if (!modelio || !modelio->setupReady) {
        return false;
    }
    modelio->uploadReady = true;
    return true;
}

// 作用：上传阶段就绪后按依赖顺序置位；失败即停止，已置位的标志不会自动回滚。
bool Faceteb::create(std::shared_ptr<FacetebIO>& modelio)
{
    if (!modelio || !modelio->uploadReady) {
        return false;
    }
    return m_pBuffer->createBuffer(modelio) &&
           m_pDescriptor->createDescriptor(modelio) &&
           m_pPipeline->createPipeline(modelio) &&
           m_pCommand->create(modelio);
}

// 作用：运行 FacetEB；返回值只表示退出码是否为 0，细分结果（如 2 = 未收敛）
//   请读 modelio->exitCode。
bool Faceteb::run(std::shared_ptr<FacetebIO>& modelio)
{
    return m_pCommand->runEB(modelio);
}

// 作用：逆序撤销 create 设置的四个标志；保留 setupReady、uploadReady 和 exitCode。
//   始终返回 true，modelio 为空时视为无需清理。
bool Faceteb::destroy(std::shared_ptr<FacetebIO>& modelio)
{
    if (!modelio) {
        return true;
    }
    m_pCommand->destroy(modelio);
    m_pPipeline->destroy(modelio);
    m_pDescriptor->destroy(modelio);
    m_pBuffer->destroy(modelio);
    return true;
}
