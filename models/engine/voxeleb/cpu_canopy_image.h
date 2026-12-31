// VoxelEB CPU 冠层成像：沿观测射线合成散射、地面反射和热辐射，按传感器波段输出。

#pragma once

// Included inside cpu_voxeleb.cpp's anonymous namespace after CanopyState.
// VoxelEB's image pass uses the *actual* ray direction even for a parallel
// camera. The angular terms are not evaluated at the nominal view centre.
namespace canopy_image {

struct Band {
    float wave;
    float beam;       // normal to the beam
    float sky;        // horizontal, uncollided
    float reference;  // horizontal beam + sky, before projection
    int thermal;      // compact Planck cache column; -1 for optical bands
};

struct Thermal {
    float shaded, sunlit, incident;
};

struct Hotspot {
    float density = 1.0f, gs = 0.5f, gv = 0.5f, size = 0.2f;

    // A soil hit inherits the last foliage segment's density, G's and leaf
    // length. Only the solid branch bounds the joint gap by both marginals.
    float joint(glm::vec3 sun, glm::vec3 view, float solar, float gap, bool solid) const
    {
        if (solar < 1.e-4f || gap < 1.e-4f) return 0.0f;
        const float ls = -std::log(solar) / gs / density;
        const float lv = -std::log(gap) / gv / density;
        if (ls > 999.0f || lv > 999.0f) return 0.0f;
        if (glm::all(glm::lessThan(glm::abs(sun - view), glm::vec3(0.01f))) && std::abs(solar - gap) < 0.01f)
            return gap;
        const float p = optics::Hotspot_Kuusk(sun, view, ls, lv, density, size, gs, gv);
        if (!std::isfinite(p)) return 0.0f;
        return solid ? (std::min)({p, solar, gap}) : std::clamp(p, 0.0f, 1.0f);
    }
};

struct Observation {
    const VoxelebIO& scene;
    const std::vector<CanopyState>& states;
    const std::vector<float>& environment;
    glm::vec3 sun;
    std::vector<Band> bands;
    std::size_t thermalCount = 0;
    std::vector<Thermal> planck;

    // 校验波段和环境场尺寸，预计算短波照明及热波段的普朗克辐亮度。
    template<class Cells>
    Observation(const VoxelebIO& scene, const Cells& cells, const std::vector<CanopyState>& states,
                const std::vector<float>& environment, int threads)
        : scene(scene), states(states), environment(environment), sun(glm::normalize(scene.light.direction))
    {
        const auto count = scene.waves.size();
        require(scene.n_wave > 0 && count == static_cast<std::size_t>(scene.n_wave), "invalid canopy image spectrum");
        require(states.size() == cells.size() && cells.size() <= environment.max_size() / count &&
            environment.size() == cells.size() * count, "inconsistent canopy state or image environment dimensions");
        const bool active = sun.y > solarCutoff;
        const float scale = 1.0f / (std::max)(sun.y, 0.05f);
        const float flux = (std::max)(scene.meteo.Rin, 0.0f);
        for (float wave : scene.waves) {
            const float nm = wave <= 2.5f ? wave * 1000.0f : wave;
            if (nm <= 2500.0f) {
                const int index = std::clamp(static_cast<int>(std::round(nm - 400.0f)), 0, int(shortwaveBands) - 1);
                const auto& shape = scene.atomconds.at(index);
                const float direct = (std::max)(shape.direct, 0.0f);
                const float beam = active ? flux * direct * 0.001f : 0.0f;
                const float sky = flux * ((std::max)(shape.diffuse, 0.0f) + (active ? 0.0f : direct)) * 0.001f;
                bands.push_back({wave, beam * scale, sky, beam + sky, -1});
            } else {
                const auto mw = optics::voxelEbThermalSolar(wave, flux, scene.light.direct, active);
                bands.push_back({wave, mw.x * scale, mw.y, mw.x + mw.y, static_cast<int>(thermalCount++)});
            }
        }

        // Planck values depend on the voxel and node but not on the ray. The
        // longwave solver stores absorbed flux, summed over both faces on leaves.
        if (!thermalCount) return;
        require(cells.size() <= planck.max_size() / thermalCount, "canopy thermal image cache is too large");
        planck.resize(cells.size() * thermalCount);
        cpu::parallelRanges(cells.size(), 256, threads, [&](std::size_t begin, std::size_t end) {
            for (auto id = begin; id < end; ++id) {
                const auto& cell = cells[id];
                if (!cell.material) continue; // inactive grid entry
                const auto spectral = static_cast<std::size_t>(cell.spectral);  // 2026-12-15：逐体元光谱行（逐列土壤光谱变体）
                const auto& tir = scene.m_meshio->fixedSpectrals.at(spectral * (shortwaveBands + 1) + shortwaveBands);
                const float a = std::clamp(1.0f - tir.reflectance - tir.transmittance, 0.0f, 1.0f);
                const auto& state = states[id];
                const float incident = a > 1.e-3f ? state.longwave / a : (std::max)(scene.meteo.Rli, 0.0f);
                const float envK = std::pow(incident * (cell.leaf ? 0.5f : 1.0f) / broadbandStefan, 0.25f) * 100.0f;
                // 叶温须在 175–380 K，非叶片温度只要求有限且为正。
                const auto valid = [&](float t) {
                    return std::isfinite(t) && (cell.leaf ? t >= 175.0f && t <= 380.0f : t > 0.0f);
                };
                const float shaded = valid(state.shadedK) ? state.shadedK : (std::max)(scene.meteo.Ta + 273.15f, 150.0f);
                const float lit = valid(state.sunlitK) ? state.sunlitK : shaded;
                for (const auto& band : bands) {
                    if (band.thermal < 0) continue;
                    planck[id * thermalCount + band.thermal] = {atmospherePlanckRadiance(band.wave, shaded),
                        atmospherePlanckRadiance(band.wave, lit), atmospherePlanckRadiance(band.wave, envK)};
                }
            }
        });
    }

    // image_environment.glsl: k is normalized by group illumination and, for
    // foliage only, by the group-mean spectral invariant w/(1-p*w).
    float collided(std::size_t id, std::size_t k, bool leaf, float w, float p) const
    {
        const float coefficient = environment[id * bands.size() + k];
        if (!(coefficient > 0.0f) || !std::isfinite(coefficient) || !(bands[k].reference > 0.0f)) return 0.0f;
        return coefficient * bands[k].reference * (leaf ? optics::leafSpectralInvariant(w, p) : 1.0f);
    }

    // 追踪一条相机射线，沿途累积各波段辐亮度并返回该次采样的权重。
    template<class Rays, class Cells>
    float trace(const Rays& rays, const Cells& cells, glm::vec3 origin, glm::vec3 direction,
                std::vector<float>& radiance) const
    {
        constexpr float pi = 3.14159265358979323846f;
        const auto view = glm::normalize(-direction);
        const auto& spectra = scene.m_meshio->spectrals;
        const auto count = bands.size();
        float gap = 1.0f;
        bool opaque = false;
        Hotspot path;
        const Canopy* last = nullptr;
        glm::vec2 phase(0.0f);
        float recollision = 0.0f;
        std::fill(radiance.begin(), radiance.end(), 0.0f);
        const auto hit = rays.walk(origin, direction, 0.001f, -1, &cells,
            [&](int id, glm::vec3 start, glm::vec3 end) {
                if (id < 0) return false; // unmodelled sky: escaped gap is uncovered
                if (gap < 0.001f) {
                    opaque = true;
                    return false;
                }
                const auto& cell = cells[id];
                const auto& state = states[id];
                const float trans = histream::voxel::transmission(rays.grid, cells, scene.stepsize_surface, start, end);
                const float removed = 1.0f - trans;
                if (last != cell.leaf) {
                    last = cell.leaf;
                    path.gs = (std::max)(optics::CanopyProjection(*last, sun), 1.e-6f);
                    path.gv = (std::max)(optics::CanopyProjection(*last, direction), 1.e-6f);
                    path.size = (std::max)(last->hspot * last->height, 1.e-4f);
                    phase = optics::CanopyPhase(*last, sun, -view);
                    recollision = optics::calReCor(last->lai);
                }
                path.density = (std::max)(cell.density, 1.e-6f);
                const float joint = path.joint(sun, view, state.solar, gap, false);
                const float lit = std::clamp(joint / (std::max)(gap, 1.e-6f), 0.0f, 1.0f);
                const auto base = static_cast<std::size_t>(cell.spectral) * count;  // 2026-12-15
                for (std::size_t k = 0; k < count; ++k) {
                    const auto& band = bands[k];
                    const auto& mat = spectra.at(base + k);
                    const float rho = std::clamp(mat.reflectance, 0.0f, 1.0f);
                    const float tau = std::clamp(mat.transmittance, 0.0f, 1.0f);
                    const float w = std::clamp(rho + tau, 0.0f, 1.0f);
                    if (band.thermal >= 0) {
                        const auto& b = planck[id * thermalCount + band.thermal];
                        radiance[k] += gap * optics::mix(b.shaded, b.sunlit, lit) * (1.0f - w) * removed;
                        radiance[k] += b.incident * removed * w * gap;
                        if (!(band.reference > 0.0f)) continue;
                    }
                    // Only the beam uses the leaf phase and joint visibility.
                    // Uncollided sky and collided irradiance are two-face totals.
                    const float gamma = (std::max)(phase.x * (rho + tau) + phase.y * tau, 0.0f);
                    const float direct = band.beam * gamma / path.gv * removed * joint;
                    const float sky = gap * removed * w * (band.sky * state.skyDiffuse) * 0.5f;
                    const float multiple = gap * removed * w * 0.5f * collided(id, k, true, w, recollision);
                    if (band.thermal < 0) {
                        radiance[k] += sky;
                        radiance[k] += multiple;
                        radiance[k] += direct;
                    } else {
                        radiance[k] += (sky + direct) / pi;
                        radiance[k] += multiple / pi;
                    }
                }
                gap *= trans;
                return true;
            });
        if (!hit) return opaque ? 1.0f : 1.0f - gap;

        const auto id = static_cast<std::size_t>(hit->index);
        const auto& link = *cells.at(id).material;
        const auto soilRow = static_cast<std::size_t>(cells.at(id).spectral);  // 2026-12-15：逐列土壤光谱变体行
        const auto& state = states[id];
        const auto& soil = scene.m_meshio->soilsets.at(link.bioId);
        const float strength = std::clamp(link.angularEffectStrength, 0.0f, 1.0f);
        glm::vec3 normal(0.0f);
        normal[hit->axis] = static_cast<float>(hit->normalSign);
        const float cosine = (std::max)(glm::dot(normal, sun), 0.0f);
        const float joint = path.joint(sun, view, cosine > 0.0f ? state.solar : 0.0f, gap, true);
        const float lit = std::clamp(joint / (std::max)(gap, 1.e-6f), 0.0f, 1.0f);
        // 按背景反射增强、土壤 BRDF 或常量反射率计算当前入射方向的权重。
        const auto weight = [&](float rho, glm::vec3 incoming) {
            if (strength > 0.0f) return optics::backgroundReflectanceWeight(rho, incoming, view, normal, strength);
            if (soil.brdfModel == 1) return optics::hapkeReflectanceWeight(rho, incoming, view, normal,
                soil.hapkeB0, soil.hapkeH, soil.hapkeG);
            return rho;
        };
        for (std::size_t k = 0; k < count; ++k) {
            const auto& band = bands[k];
            const auto& mat = spectra.at(soilRow * count + k);
            const float rho = std::clamp(mat.reflectance, 0.0f, 1.0f);
            if (band.thermal >= 0) {
                const auto& b = planck[id * thermalCount + band.thermal];
                const float tau = std::clamp(mat.transmittance, 0.0f, 1.0f);
                const float emissivity = optics::surfaceThermalEmissivity(rho, tau, view, normal, strength);
                radiance[k] += gap * optics::mix(b.shaded, b.sunlit, lit) * emissivity;
                radiance[k] += b.incident * std::clamp(1.0f - tau - emissivity, 0.0f, 1.0f) * gap;
                if (!(band.reference > 0.0f)) continue;
            }
            const float diffuse = gap * weight(rho, normal);
            const float sky = diffuse * (band.sky * state.skyDiffuse);
            const float multiple = diffuse * collided(id, k, false, 0.0f, 0.0f);
            const float direct = weight(rho, sun) * band.beam * cosine * joint;
            if (band.thermal < 0) {
                radiance[k] += sky;
                radiance[k] += multiple;
                radiance[k] += direct;
            } else {
                radiance[k] += (sky + direct) / pi;
                radiance[k] += multiple / pi;
            }
        }
        return 1.0f;
    }
};

} // namespace canopy_image

// soilMoisture（可空）：2026-12-15 逐体元表层含水量（逐体元水柱，求解时刻），交给被动微波 / 雷达，与 GPU voxelAirs.soilMoisture 同义。
// captured（可空）：2026-12-16 control.voxelSensitivity：只把每个视角的成品影像（与 TIFF 同一数值）追加到 captured，
//   不写 TIFF、统计文件与微波产品。
template<class Rays, class Cells>
void observeCanopy(std::shared_ptr<FileIO>& input, std::shared_ptr<VoxelebIO>& scene, Geometry& geometry,
                   int node, int threads, const Rays& rays, const Cells& cells,
                   const std::vector<CanopyState>& states, const std::vector<float>& environment,
                   const std::vector<float>* soilMoisture = nullptr,
                   std::vector<std::vector<float>>* captured = nullptr)
{
    const auto& project = *input->m_pVoxelebXml;
    const auto& atmosphere = project.atmospherexml;
    const int width = scene->imageSize.x, height = scene->imageSize.y;
    const int samples = project.settingxml.n_sample;
    require(width > 0 && height > 0 && samples > 0 && samples <= std::numeric_limits<int>::max() - 16 &&
        !scene->angles.empty(), "invalid canopy observation dimensions, samples or views");
    require(project.sensorxml.projection == Projection::PARALLAL && !project.settingxml.skyboxEnabled &&
        !project.settingxml.heterogeneousVoxel && project.settingxml.periodicNeighborCount == 0,
        "canopy observation requires parallel views and nonperiodic homogeneous cells without skybox");
    const canopy_image::Observation observation(*scene, cells, states, environment, threads);
    const auto count = observation.bands.size();
    const auto pixels = static_cast<std::size_t>(width) * height;
    require(pixels <= std::numeric_limits<std::uint32_t>::max() && pixels <= std::vector<float>().max_size() / count,
        "canopy image exceeds pixel or host address range");
    const auto seed = static_cast<std::uint32_t>(scene->setting.frame) * static_cast<std::uint32_t>(samples);
    const auto names = bandNames(*scene);
    const auto statisticsPath = std::filesystem::path(scene->projectDir) / "result_statistics.txt";
    std::ofstream statistics;
    if (!captured) {
        statistics.open(statisticsPath, node == scene->startTimeNode ? std::ios::trunc : std::ios::app);
        if (!statistics) throw std::runtime_error("VoxelEB native CPU cannot open canopy observation statistics");
        if (node == scene->startTimeNode)
            statistics << "t SZA SAA VZA VAA wavelength " << (scene->isTemperature ? "Temperature_K" : "Radiance") << '\n';
    }

    std::vector<float> source(pixels * count), output(pixels * count);
    std::vector<std::size_t> mapping(pixels);
    std::size_t failedViews = 0;
    for (const auto& angle : scene->angles) {
        // createSensor is the host path of updateAngle without Vulkan uploads.
        const auto sensor = geometry.createSensor(scene->voxelSize_XZY, scene->voxelOrigin_XZY, angle.vza, angle.vaa);
        const auto origin = glm::vec3(sensor.viewInverse * glm::vec4(0, 0, 0, 1)) + rays.half;
        Eigen::VectorXd cx, cy;
        geometry.orthcorrect(scene, angle.vza, angle.vaa, cx, cy);
        cpu::parallelRanges(pixels, 64, threads, [&](std::size_t begin, std::size_t end) {
            std::vector<float> radiance(count), sum(count);
            for (auto pixel = begin; pixel < end; ++pixel) {
                const auto x = pixel % width, y = pixel / width;
                const double sx = x * cx[0] + y * cx[1] + x * y * cx[2] + cx[3];
                const double sy = x * cy[0] + y * cy[1] + x * y * cy[2] + cy[3];
                // As in Voxeleb::output, truncate source coordinates towards zero.
                mapping[pixel] = sx > -1 && sx < width && sy > -1 && sy < height
                    ? static_cast<std::size_t>(static_cast<int>(sy)) * width + static_cast<int>(sx) : pixels;
                std::fill(sum.begin(), sum.end(), 0.0f);
                float covered = 0.0f;
                // 由像元内偏移生成观测射线，累加该样本的权重与各波段信号。
                const auto sample = [&](float du, float dv) {
                    const float u = (static_cast<float>(x) + du) / width * 2.0f - 1.0f;
                    const float v = (static_cast<float>(y) + dv) / height * 2.0f - 1.0f;
                    const auto target = sensor.projInverse * glm::vec4(u, v, 1, 1);
                    const auto dir = glm::normalize(glm::vec3(sensor.viewInverse * glm::vec4(glm::normalize(glm::vec3(target)), 0)));
                    covered += observation.trace(rays, cells, origin, dir, radiance);
                    for (std::size_t k = 0; k < count; ++k) sum[k] += radiance[k];
                };
                raytracing::PixelSampler sampler(static_cast<std::uint32_t>(pixel), seed, false);
                for (int s = 0; s < samples; ++s) {
                    sampler.sample(s);
                    const auto jitter = sampler.primary();
                    sample(jitter[0], jitter[1]);
                }
                int attempts = samples;
                if (covered <= 1.e-3f * attempts) {
                    for (int sy = 0; sy < 4; ++sy)
                        for (int sx = 0; sx < 4; ++sx) sample((sx + 0.5f) * 0.25f, (sy + 0.5f) * 0.25f);
                    attempts += 16;
                }
                for (std::size_t k = 0; k < count; ++k) {
                    const auto& band = observation.bands[k];
                    float value = covered > 1.e-3f * attempts ? sum[k] / covered : 0.0f;
                    if (band.thermal < 0) {
                        const float hdrf = band.reference > 1.e-8f ? value / band.reference : 0.0f;
                        value = std::isfinite(hdrf) ? (std::max)(hdrf, 0.0f) : 0.0f;
                    }
                    source[k * pixels + pixel] = value;
                }
            }
        });

        // outputTxt averages positive orthorectified values *without* the LUT.
        // The TIFF corrects radiance before inversion, never sample temperatures.
        const float altitude = (std::max)(0.0f, project.sensorxml.position.z) / 1000.0f;
        for (std::size_t k = 0; k < count; ++k) {
            const auto& band = observation.bands[k];
            const auto correction = sampleAtmosphereLut(atmosphere, band.wave <= 50.0f ? band.wave * 1000.0f : band.wave,
                                                        altitude, angle.vza);
            // 仅在请求亮温且热波段辐亮度为正时做普朗克反演。
            const auto finish = [&](float value) {
                return band.thermal >= 0 && scene->isTemperature && value > 0.0f
                    ? atmosphereInversePlanckTemperature(band.wave, value) : value;
            };
            double sum = 0.0;
            std::size_t valid = 0;
            for (std::size_t pixel = 0; pixel < pixels; ++pixel) {
                const float raw = mapping[pixel] < pixels ? source[k * pixels + mapping[pixel]] : 0.0f;
                const float value = finish(raw);
                if (value > 0.0f) {
                    sum += value;
                    ++valid;
                }
                output[k * pixels + pixel] = atmosphere.enabled
                    ? finish(atmosphereApplyCorrection(raw, correction, band.wave, false)) : value;
            }
            if (!captured)
                statistics << scene->meteo.t << ' ' << angle.sza << ' ' << angle.saa << ' ' << angle.vza << ' '
                           << angle.vaa << ' ' << band.wave << ' ' << (valid ? static_cast<float>(sum / valid) : 0.0f) << '\n';
        }
        if (captured) {  // 2026-12-16：敏感度只取影像
            captured->push_back(output);
            continue;
        }
        std::cout << "OBSERVATION\t    vza_" << angle.vza << "    vaa_" << angle.vaa
                  << "    sza_" << angle.sza << "    saa_" << angle.saa << std::endl;
        // As on GPU, a file error must not suppress subsequent views. Notify
        // the node's product-status handler once the remaining views are done.
        try {
            if (project.sensorxml.isImage && !input->writeTIFData(scene->projectDir, output.data(), width, height,
                    scene->n_wave, angle, scene->meteo.t, atmosphere.enabled ? "_v_a" : "_v", -1, false, names))
                throw std::runtime_error("GeoTIFF output failed");
        } catch (const std::exception& error) {
            ++failedViews;
            std::cerr << "VoxelEB CPU node " << node << " view " << angle.vza << '/' << angle.vaa
                      << ": " << error.what() << '\n';
        }
        if (project.sensorxml.isImage && (project.microwavexml.enabled || project.radarxml.enabled) &&
            scene->m_voxelio && scene->m_meshio && scene->m_instanceio) {
            try {
                std::vector<histream::mw3d::VoxelTempState> mwTemps(states.size());
                for (std::size_t idx = 0; idx < states.size(); ++idx)
                    mwTemps[idx] = {states[idx].sunlitK, states[idx].shadedK, states[idx].solar};
                const auto kinds = histream::mw3d::classifyVoxelMeshes(*scene->m_meshio, project.propxmls);
                histream::mw3d::VoxelSceneView view;
                view.grid = scene->m_voxelio->nanoHandle.grid<int32_t>();
                view.voxels = &scene->m_voxelio->voxellinks;
                view.meshes = &scene->m_meshio->meshLinks;
                view.instances = &scene->m_instanceio->instanceLinks;
                view.canopies = &scene->m_meshio->canopies;
                view.soilsets = &scene->m_meshio->soilsets;
                view.voxelTemps = &mwTemps;
                view.voxelSoilMoisture = soilMoisture;  // 2026-12-15：为空时沿用材质/BSM 含水量（原行为）
                view.meshKindOverrides = &kinds;
                view.bsmSmc = scene->m_meshio->bsm.SMC;
                view.voxelSizeXzy = scene->voxelSize_XZY;
                view.voxelLengthM = scene->stepsize_surface;
                histream::mw3d::VoxelViewRequest req;
                req.sensor = sensor;
                req.width = width;
                req.height = height;
                req.perspective = false;
                req.orthCx = cx;
                req.orthCy = cy;
                req.angle = angle;
                req.time = scene->meteo.t;
                req.kpos = -1;
                req.outputDir = scene->projectDir;
                req.threads = threads;
                if (project.microwavexml.enabled &&
                    !histream::mw3d::renderAndWriteVoxelMicrowave(view, project.microwavexml, req, *input))
                    std::cerr << "VoxelEB CPU canopy node " << node << ": warning: passive microwave GeoTIFF output failed\n";
                if (project.radarxml.enabled &&
                    !histream::mw3d::renderAndWriteVoxelRadar(view, project.radarxml, req, *input))
                    std::cerr << "VoxelEB CPU canopy node " << node << ": warning: active radar GeoTIFF output failed\n";
            } catch (const std::exception& error) {
                std::cerr << "VoxelEB CPU canopy node " << node << ": warning: microwave/radar output failed (" << error.what() << ")\n";
            }
        }
    }
    if (captured) return;  // 2026-12-16：敏感度捕获模式没有打开统计文件
    statistics.close();
    if (!statistics) throw std::runtime_error("VoxelEB native CPU canopy statistics output failed");
    if (failedViews) throw std::runtime_error(std::to_string(failedViews) + " canopy GeoTIFF outputs failed");
}
