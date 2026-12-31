// VoxelEB CPU 冠层执行入口：协调水分、辐射、能量求解、断点和观测输出的时间节点顺序。

#pragma once
// Host-only execution: no device initialization, staging buffers or Vulkan calls.
// finalTemps（可空）：2026-12-15 返回最后节点逐体元受光/阴影温度与受光比例（供体元主动传感器，与 GPU downloadVoxelState 同义）。
// finalSoilMoisture（可空）：2026-12-15 启用逐体元水柱时返回最后节点求解时刻的逐体元表层含水量（非土壤 -1），供毫米波。
// rasterSoil / waterInitial（可空）：2026-12-15 三维栅格参数的土壤含水量（不开 soilWater：逐体元材质与逐列光谱；
//   开 soilWater：水柱表层初值），见 cpu_raster_soil.h。
int runCanopy(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry,
              int threads, SoilMaterial soil, CpuWaterInput& water,
              std::vector<histream::mw3d::VoxelTempState>* finalTemps = nullptr,
              std::vector<float>* finalSoilMoisture = nullptr,
              RasterSoilNode* rasterSoil = nullptr, const std::vector<float>* waterInitial = nullptr)
{
    const auto& project = *input->m_pVoxelebXml;
    const auto& weather = scene->meteos;
    const size_t count = scene->m_voxelio->voxellinks.size();
    std::cout << "VOXELEB_CPU\tturbid canopy\t" << threads << " threads\tvoxels=" << count
              << "\tmethod=" << soil.method << "\tleafModel=" << scene->vegetationTemperatureMethod
              << "\torders=" << scene->shortwaveScatteringOrders << std::endl;
    std::filesystem::create_directories(scene->projectDir);
    // 2026-12-15：逐列土壤光谱的变体行须在建辐射缓存之前追加到光谱表（与 GPU 在建缓冲之前追加同一函数）。
    water_optics::SoilSpectrumVariants variants;
    if (water.enabled && water.options.soilSpectrum == SoilSpectrumMethod::perColumn)
        variants.reserve(*input, *scene, water.config.saturation, water.options.soilSpectrumStep);
    CanopyRadiation radiation(*scene, threads);
    std::vector<CanopyState> states(count);
    VoxelHostOutput out;
    out.directions.resize(count); out.radiation.resize(count); out.flux.resize(count);
    out.temperatures.resize(count); out.photons.resize(count); out.resistance.resize(count);
    if (scene->isEnergyProcess && soil.method == 2) out.profile.resize(count * TLAST_STRIDE);
    radiation.each([&](size_t i) {
        auto& s = states[i];
        s.sunlitK = s.shadedK = radiation.cells[i].leaf ? weather[scene->startTimeNode].Ta + 273.15f : project.meteoxml.meta.Tsold;
    });
    Voxeleb writer;
    const auto source = scene->light;
    int status = 0;
    bool ranNode = false;  // 2026-12-15：供 finalTemps
    // 2026-12-15：逐体元水柱（每个土壤体元柱一根，叶片归其下方的柱）取代原全场单水柱 WaterFootprint/WaterNode。
    std::unique_ptr<VoxelWaterField> field;
    if (water.enabled) {
        try {
            field = std::make_unique<VoxelWaterField>(water, *input, *scene, "native-cpu", waterInitial);  // 2026-12-15：栅格初值
        } catch (const std::exception& e) {
            std::cerr << "VOXEL_WATER\tfallback\tfixed moisture: " << e.what() << std::endl;
            water.enabled = false;
        }
    }
    CpuEbCheckpoint checkpoint(*input, *scene, states, status, water, field.get());
    std::vector<SoilMaterial> materials;
    std::vector<float> voxelMoisture;  // 2026-12-15：逐体元表层含水量（被动/主动微波）
    physical_flow::forEnergyNodes(checkpoint.firstNode(), scene->endTimeNode, [&](int node) {
        const auto& meteo = weather[node];
        scene->k_node = node;
        scene->nodeStateSuspect = false;
        scene->meteo = meteo;
        for (auto& a : scene->angles) Geometry::updateSolarAngle(scene, a);
        const auto& angle = scene->angles.front();
        const auto& measured = input->m_meteoMeasuredSplit.at(node);
        const auto split = shortwave_split::split(project.lightxml.diffuseFractionMode, project.lightxml.direct,
            meteo.Rin, angle.sza, static_cast<int>(std::floor(meteo.t)), measured[0], measured[1]);
        scene->nodeDirectFraction = split.directFraction;
        scene->light = geometry.createLight(angle.sza, angle.saa, split.directFraction, 1.f - split.directFraction,
                                            source.solarTemperature, source.skyTemperature, source.Rin);
        if (scene->diffuseFractionMode == shortwave_split::kModeErbs) {
            for (size_t k = 0; k < shortwaveBands; ++k) {
                const auto& shape = input->m_unitShortwaveShapes.at(k);
                scene->atomconds.at(k).direct = shape.direct * split.directFraction;
                scene->atomconds[k].diffuse = shape.diffuse * (1.f - split.directFraction);
            }
        }
        bool optical = false;
        if (field) {
            // 2026-12-15：土壤光谱按 soilSpectrum：per-column 时每列指向其表层含水量的 BSM 变体行（scene->voxelSpectralRows），
            //   否则按全场平均表层含水量改写背景光谱行（原行为）。随后刷新辐射缓存里的逐体元光谱行与发射率。
            const double surface = field->begin(node, meteo.dTime);
            optical = field->updateOptics(*input, *scene, surface, &variants);
            if (optical || field->perColumnSpectra()) radiation.refreshSoilOptics();
            field->materials(*input, *scene, soil, materials);
            voxelMoisture = field->voxelSurfaceMoisture();
        } else if (rasterSoil && rasterSoil->update(*input, *scene, node, soil, materials, voxelMoisture)) {
            // 2026-12-15：三维栅格参数：逐体元材质与逐列 BSM 光谱行（scene->voxelSpectralRows），刷新辐射缓存的光谱行与发射率。
            radiation.refreshSoilOptics();
            optical = true;
        }
        const bool perVoxel = field || (rasterSoil && rasterSoil->active());  // 2026-12-15
        // 2026-12-16：control.voxelSensitivity：过境节点（最后一个节点）求解前保存温度历史（soilState，不可变共享对象）。
        const bool sensitivityNode = !project.settingxml.voxelSensitivityGroups.empty() && node == scene->endTimeNode - 1;
        std::vector<CanopyState> preStates;
        if (sensitivityNode) preStates = states;
        const auto nodeBegin = std::chrono::steady_clock::now();
        const bool closed = solveCanopyEnergy(*scene, meteo, soil, states, threads,
            [&] { radiation.shortwave(states); }, [&] { radiation.longwave(states); }, perVoxel ? &materials : nullptr);
        const double nodeSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - nodeBegin).count();
        // 先用终评通量回扣水柱；观测继续使用求解时的光谱和含水量快照。
        if (field) field->finish(node, *input, *scene, meteo.dTime, [&](std::size_t i) {
            const auto& s = states[i];
            return VoxelWaterSample{s.sunlitK, s.shadedK, s.solar, s.sunlit.latent, s.shaded.latent,
                                    s.grossSun, s.grossShade, s.retainedPreviousState,
                                    s.wetSun, s.wetShade};
        }, optical);
        radiation.each([&](size_t i) {
            const auto& s = states[i];
            out.directions[i] = {s.solar, s.skyDiffuse};
            out.radiation[i] = {s.direct, s.diffuse, 0.f, s.longwave};
            out.temperatures[i] = {s.sunlitK, s.shadedK, s.solar, 0, 0, uint32_t(s.retainedPreviousState)};
            out.photons[i] = {s.directPar, s.diffusePar};
            out.resistance[i] = {s.rssSun, s.rssShade};
            out.flux[i] = {s.sunlit.sensible, s.shaded.sensible, s.sunlit.latent, s.shaded.latent,
                           s.sunlit.storage, s.shaded.storage, s.grossSun, s.grossShade, s.netSun, s.netShade};
            if (s.soilState && !out.profile.empty()) for (int k = 0; k < kCpuSoilColumnLayers; ++k) {
                const float t = s.soilState->profileC[k];
                out.profile[i * TLAST_STRIDE + k] = {t, t};
            }
        });
        size_t failed = 0, active = 0;
        scene->energyFinalUnconvergedStateCount = scene->energyRetainedPreviousStateCount = 0;
        float residual = 0;
        for (size_t i = 0; i < count; ++i) if (scene->m_voxelio->voxellinks[i].isValid) {
            const auto& s = states[i];
            ++active;
            scene->energyRetainedPreviousStateCount += s.retainedPreviousState;
            for (const float x : {s.sunlit.residual, s.shaded.residual})
                if (!(std::abs(x) <= 2.f)) ++scene->energyFinalUnconvergedStateCount;
            if (s.retainedPreviousState || !std::isfinite(s.residual) || s.residual > 2.f) ++failed;
            residual = (std::max)(residual, s.residual);
        }
        std::cout << "VOXELEB_CANOPY\tnode=" << node << "\tclosed=" << closed << "\tunconverged=" << failed
                  << '/' << active << "\tmaxResidual=" << residual << std::endl;
        scene->energyActiveVoxelCount = static_cast<uint32_t>(active);
        scene->energyFailedVoxelCount = static_cast<uint32_t>(failed);
        out.decision = stream_engine::classifyEnergyConvergenceRobust(
            failed, active, project.settingxml.maxUnconvergedFraction);
        scene->energyExceededMaximum = out.decision.exceededMaximum;
        try {
            writer.outputVoxel(scene, input, &out);
            writeNativeScattering(std::filesystem::path(scene->projectDir) / "diagnostics", node,
                                   meteo.Rin > 0 ? scene->shortwaveScatteringOrders : 0, active);
        } catch (const std::exception& e) {
            std::cerr << "VoxelEB CPU node " << node << " diagnostic error: " << e.what() << std::endl;
            status = 1;
        }
        try {
            observeCanopy(input, scene, geometry, node, threads, radiation.rays, radiation.cells, states, radiation.environment,
                          perVoxel ? &voxelMoisture : nullptr);
        } catch (const std::exception& e) {
            std::cerr << "VoxelEB CPU node " << node << " product error: " << e.what() << std::endl;
            status = 1;
        }
        if (!status && out.nodeConvergence(*scene) == stream_engine::EnergyConvergence::Warning)
            status = stream_engine::kEnergyConvergenceWarningExit;
        checkpoint.commit(node, states, status);
        // 2026-12-16：control.voxelSensitivity（voxel_sensitivity.h；与 GPU Voxeleb::runSensitivity 同一做法）。工作副本 =
        //   收敛态（states）+ 上一节点温度历史（preStates 的 soilState）；原 states 与已写产品不变。失败只 warning。
        if (sensitivityNode) {
            namespace vs = sensitivity;
            std::vector<std::string> warnings = project.settingxml.voxelSensitivityWarnings;
            std::vector<vs::Record> records;
            const int iterations = project.settingxml.voxelSensitivityIterations;
            const float soilSaturation = water.enabled ? float(water.config.saturation)
                : rasterSoil && rasterSoil->active() ? rasterSoil->saturation() : vs::saturation(*scene);
            const auto savedRows = scene->voxelSpectralRows;
            const auto savedIterations = scene->energyIterations;
            const bool savedFinalized = scene->energyFinalized, savedCommitted = scene->energyStateCommitted;
            const auto savedAero = scene->stabilityAeroUpdates;
            const auto savedChange = scene->stabilityChange;
            // 2026-12-17：radiation.shortwave(work) 改写 radiation.environment（成像多次散射环境项），每侧之后恢复，
            //   后面的组与运行结束时的状态不依赖组顺序。
            const auto savedEnvironment = radiation.environment;
            bool opticsChanged = false;
            for (const auto& group : project.settingxml.voxelSensitivityGroups) {
                vs::Record record;
                record.name = group.name;
                record.parameter = vs::parameterName(group.parameter);
                record.step = group.step;
                const auto begin = std::chrono::steady_clock::now();
                try {
                    const auto selected = vs::voxelSelection(group, *scene, project.scenexml.background, warnings);
                    if (selected.empty()) {
                        record.status = "skipped";
                        records.push_back(record);
                        continue;
                    }
                    record.voxels = std::size_t(std::count(selected.begin(), selected.end(), 1));
                    // 2026-12-17：土壤组两侧含水量（有变体表时取到光谱变体格点，阻抗 / 热性质 / 光谱同一 θ±）与实际 ln 步长。
                    water_optics::SoilSpectrumVariants* table = nullptr;
                    vs::MoistureSteps steps;
                    if (group.parameter == 0) {
                        table = rasterSoil ? rasterSoil->variants() : nullptr;
                        if (!table && field && field->perColumnSpectra() && variants.active()) table = &variants;
                        std::vector<float> theta(count, -1.0f);
                        for (std::size_t i = 0; i < count; ++i)
                            if (selected[i]) theta[i] = perVoxel ? materials[i].moistureFraction : soil.moistureFraction;
                        steps = vs::moistureSteps(selected, theta, group.step, table);
                        record.setMoisture(steps);
                        if (steps.unchanged)
                            warnings.push_back("voxelSensitivity 组 " + group.name + "：" + std::to_string(steps.unchanged) +
                                               " 个选中土壤体元含水量 ≤ 0 或量化后两侧相同，未扰动");
                        if (steps.perturbed == 0) {
                            record.status = "skipped";
                            record.message = "soil moisture identical on both sides after quantization (step " +
                                             std::to_string(steps.quantum) + ")";
                            warnings.push_back("voxelSensitivity 组 " + group.name + "：两侧含水量量化后相同（Δ = 0），已跳过；请增大 step");
                            records.push_back(record);
                            continue;
                        }
                    }
                    const double denominatorStep = group.parameter == 0 ? record.effectiveStep : group.step;
                    std::vector<std::vector<float>> images[2];
                    for (int side = 0; side < 2; ++side) {
                        const double sign = side == 0 ? 1.0 : -1.0;
                        auto work = states;
                        for (std::size_t i = 0; i < count; ++i) work[i].soilState = preStates[i].soilState;
                        Meteo perturbed = meteo;
                        if (group.parameter == 2) perturbed.Ta = float(meteo.Ta + sign * group.step);
                        if (group.parameter == 3) perturbed.u = float(meteo.u * (1.0 + sign * group.step));
                        scene->meteo = perturbed;
                        if (group.parameter == 1)
                            for (std::size_t i = 0; i < count; ++i) if (selected[i]) work[i].vcmaxScale = float(1.0 + sign * group.step);
                        std::vector<SoilMaterial> perturbedMaterials;
                        const std::vector<SoilMaterial>* useMaterials = perVoxel ? &materials : nullptr;
                        if (group.parameter == 0) {
                            perturbedMaterials = perVoxel ? materials : std::vector<SoilMaterial>(count, soil);
                            std::vector<float> moisture(count, -1.0f);
                            for (std::size_t i = 0; i < count && i < steps.active.size(); ++i) if (steps.active[i])
                                moisture[i] = side == 0 ? steps.plus[i] : steps.minus[i];
                            if (table) {
                                std::vector<int> rows;
                                water_optics::assignSoilRows(*table, *input, *scene, moisture, rows);
                                auto merged = savedRows;
                                merged.resize(count, -1);
                                for (std::size_t i = 0; i < count && i < rows.size(); ++i) if (steps.active[i]) merged[i] = rows[i];
                                scene->voxelSpectralRows = merged;
                                radiation.refreshSoilOptics();
                                opticsChanged = record.spectraRecomputed = true;
                            }
                            const auto& rowsNow = scene->voxelSpectralRows;
                            for (std::size_t i = 0; i < count; ++i) if (steps.active[i]) {
                                const auto fresh = soilAtMoisture(*input, *scene, moisture[i], soilSaturation, i < rowsNow.size() ? rowsNow[i] : -1);
                                auto& m = perturbedMaterials[i];
                                m.vaporResistance = fresh.vaporResistance;
                                m.longwaveEmissivity = fresh.longwaveEmissivity;
                                m.moistureFraction = fresh.moistureFraction;
                                m.heatCapacity = fresh.heatCapacity;
                                m.density = fresh.density;
                                m.conductivity = fresh.conductivity;
                            }
                            useMaterials = &perturbedMaterials;
                        }
                        // 除逐列土壤光谱扰动外，热启动沿用基态短波。
                        solveCanopyEnergy(*scene, perturbed, soil, work, threads,
                            [&] { if (table) radiation.shortwave(work); }, [&] { radiation.longwave(work); }, useMaterials, iterations);
                        observeCanopy(input, scene, geometry, node, threads, radiation.rays, radiation.cells, work, radiation.environment,
                                      perVoxel ? &voxelMoisture : nullptr, &images[side]);
                        scene->meteo = meteo;
                        if (record.spectraRecomputed) { scene->voxelSpectralRows = savedRows; radiation.refreshSoilOptics(); }
                        if (group.parameter == 0 && table) radiation.environment = savedEnvironment;
                    }
                    const std::string suffix = project.atmospherexml.enabled ? "_v_a" : "_v";
                    for (std::size_t view = 0; view < images[0].size() && view < images[1].size() && view < scene->angles.size(); ++view)
                        record.files.push_back(vs::writeImage(*input, scene->projectDir, group.name,
                            vs::derivative(images[0][view], images[1][view], denominatorStep), scene->imageSize.x, scene->imageSize.y,
                            scene->n_wave, scene->angles[view], meteo.t, suffix, -1, bandNames(*scene)));
                } catch (const std::exception& e) {
                    record.status = "failed";
                    record.message = e.what();
                    warnings.push_back("voxelSensitivity 组 " + group.name + " 失败（" + e.what() + "），已跳过");
                    scene->meteo = meteo;
                    // 2026-12-17：恢复光谱行后同样刷新辐射缓存的逐体元光谱行与发射率，并恢复成像环境项。
                    try {
                        scene->voxelSpectralRows = savedRows;
                        radiation.refreshSoilOptics();
                        radiation.environment = savedEnvironment;
                    } catch (const std::exception& restoreError) {
                        warnings.push_back(std::string("voxelSensitivity 组 ") + group.name + " 失败后恢复光谱缓存失败（" +
                                           restoreError.what() + "）");
                    }
                }
                record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                std::cout << "VOXEL_SENSITIVITY\tgroup=" << record.name << "\tparameter=" << record.parameter << "\tstep=" << record.step
                          << "\tvoxels=" << record.voxels << "\titerations=" << iterations << "\tseconds=" << record.seconds
                          << "\tstatus=" << record.status << std::endl;
                records.push_back(record);
            }
            // 2026-12-17：恢复失败也写 index.json（stateRestored = false）。
            bool restored = true;
            try {
                if (opticsChanged) { scene->voxelSpectralRows = savedRows; radiation.refreshSoilOptics(); }
                radiation.environment = savedEnvironment;
            } catch (const std::exception& e) {
                restored = false;
                warnings.push_back(std::string("voxelSensitivity：恢复光谱缓存失败（") + e.what() + "）；原产品已写出不受影响");
            }
            scene->energyIterations = savedIterations;
            scene->energyFinalized = savedFinalized;
            scene->energyStateCommitted = savedCommitted;
            scene->stabilityAeroUpdates = savedAero;
            scene->stabilityChange = savedChange;
            for (const auto& w : warnings) std::cerr << "VOXEL_SENSITIVITY\twarning\t" << w << std::endl;
            vs::writeIndex(scene->projectDir, "native-cpu", node, meteo.t, iterations, nodeSeconds, records, warnings, restored);
        }
        std::cout << "PROGRESS\t" << (100 * (node + 1 - checkpoint.firstNode()) / (scene->endTimeNode - checkpoint.firstNode()))
                  << "\tVoxelEB CPU canopy node " << node << std::endl;
        ranNode = true;
        return true;
    });
    // 2026-12-15：与 cpu_canopy_image.h 被动/主动微波同一构建（sunlitK、shadedK、solar）。
    if (finalTemps && ranNode) {
        finalTemps->resize(states.size());
        for (std::size_t idx = 0; idx < states.size(); ++idx)
            (*finalTemps)[idx] = {states[idx].sunlitK, states[idx].shadedK, states[idx].solar};
    }
    if (finalSoilMoisture && ranNode && (field || (rasterSoil && rasterSoil->active()))) *finalSoilMoisture = voxelMoisture;  // 2026-12-15
    return status;
}
