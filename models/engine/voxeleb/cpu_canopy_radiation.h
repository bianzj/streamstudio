// VoxelEB CPU 冠层辐射：缓存稀疏体元的角度路径，供逐节点短波多次散射和长波交换复用。

#pragma once
// Included by cpu_voxeleb.cpp inside its implementation namespace. The immutable
// visibility paths are shared by all spectral groups, orders and time nodes.
struct CanopyCell {
    const Canopy* leaf{};
    const MeshLink* material{};
    glm::vec3 point{};
    float density{}, emissivity{}, recollision{};
    size_t mesh{};
    // 2026-12-15：本体元的光谱行（缺省 = 网格 spectralId；逐列土壤光谱时为 BSM 变体行）与短波散射分组
    //   （分组 = 网格号；变体行的土壤体元为 网格数 + 光谱行号，同组体元的材质与光谱都相同）。
    int spectral{};
    size_t group{};
};

struct CanopyRadiation {
    using Rays = voxel::ProxyTraversal<VoxelebIO, CanopyCell>;
    static constexpr int N = voxel::angleCount;
    using Field = std::array<float, N>;
    struct Term { int cell; float weight; };
    struct Path {
        uint32_t begin{};
        float sky{};
        // The forward lookup can select soil through a side of a foliage
        // proxy. The material comes from the grid, the normal from that hit.
        int8_t face{};  // signed (axis + 1), zero for paths without a solid
    };
    struct SideHit { int direction, cell, face; float source; };
    struct Row {
        std::array<Path, N + 1> paths{};
        std::vector<Term> terms;
        Field weights{};
    };
    struct Group {
        float rho{}, tau{}, wavelength{}, gain{1}, invariant{1};
        Field beam{};
        std::array<Field, N> kernel{};
    };
    const VoxelebIO& scene;
    int threads;
    std::vector<CanopyCell> cells;
    Rays rays;
    // Keep geometry immutable. Uncached rows are retraced into thread-local
    // scratch instead of reducing the angular set or truncating long paths.
    std::vector<std::unique_ptr<Row>> sw, lw;
    std::vector<std::vector<SideHit>> sideHits;
    std::vector<float> environment, emission;
    std::vector<Field> incident, induced;
    const std::array<glm::vec3, N> dirs = voxel::diffuseDirections();
    std::array<Field, N> reflection{};
    std::vector<int> sensorBand;

    // 并行分块，仅对有效体元索引调用回调。
    template<class F> void each(F fn) const {
        cpu::parallelRanges(cells.size(), 16, threads, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) if (scene.m_voxelio->voxellinks[i].isValid) fn(i);
        });
    }
    // 将方向余弦限于定义域，计算球形叶倾角分布的非负角核。
    static float spherical(float cosine) {
        const float c = std::clamp(cosine, -1.f, 1.f);
        return (std::max)(0.f, std::sqrt((std::max)(1.f - c*c, 0.f)) + (3.14159265358979323f - std::acos(c))*c);
    }
    // 取固定光谱行末的热红外记录，按 1−反射率−透射率计算吸收率。
    float thermalAbsorptance(int spectral) const {
        const auto& tir = scene.m_meshio->fixedSpectrals.at(size_t(spectral) * (shortwaveBands + 1) + shortwaveBands);
        return 1.f - tir.reflectance - tir.transmittance;
    }
    // 未指定逐列变体时使用网格材质的默认光谱行。
    float thermalAbsorptance(const MeshLink& material) const { return thermalAbsorptance(material.spectralId); }

    // Only absorptance survives across nodes; the spectral groups and image
    // bands are rebuilt for each node. Geometry and cached paths stay valid.
    // 2026-12-15：同时按 scene.voxelSpectralRows（逐列土壤光谱，空 = 全部用网格光谱）重设每个体元的光谱行、
    //   分组与热红外发射率；全场平均模式下背景行内容已改写，同样在这里刷新发射率。
    void refreshSoilOptics() {
        const auto& rows = scene.voxelSpectralRows;
        const size_t meshes = scene.m_meshio->meshLinks.size();
        for (size_t i = 0; i < cells.size(); ++i) {
            auto& cell = cells[i];
            if (!cell.material) continue;
            const int row = i < rows.size() && rows[i] >= 0 ? rows[i] : cell.material->spectralId;
            cell.spectral = row;
            cell.group = row == cell.material->spectralId ? cell.mesh : meshes + size_t(row);
            cell.emissivity = thermalAbsorptance(row);
        }
    }

    // 解析体元光学属性与传感器波段，在内存预算内预存短波和长波路径。
    CanopyRadiation(const VoxelebIO& scene, int threads) : scene(scene), threads(threads),
        cells(scene.m_voxelio->voxellinks.size()), rays(scene, *scene.m_voxelio->nanoHandle.grid<int32_t>(), true),
        sw(cells.size()), lw(cells.size()), sideHits(cells.size()), emission(cells.size()), incident(cells.size()), induced(cells.size()) {
        require(scene.n_wave > 0 && cells.size() <= environment.max_size() / scene.n_wave, "invalid canopy field size");
        environment.resize(cells.size() * scene.n_wave);
        for (float wave : scene.waves) sensorBand.push_back(optics::imageEnvironmentBand(wave));
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto& v = scene.m_voxelio->voxellinks[i];
            auto& cell = cells[i];
            cell.mesh = scene.m_instanceio->instanceLinks.at(v.instanceId).meshId;
            const auto& m = scene.m_meshio->meshLinks.at(cell.mesh);
            cell.material = &m;
            cell.point = glm::vec3(v.voxelId) + glm::vec3(0.5f);
            if (m.type == int(Type::VEGETATION)) {
                cell.leaf = &scene.m_meshio->canopies.at(m.canopyId);
                // 2026-12-15：与着色器 ResolveTurbidDensity 同一规则（三维栅格参数的逐体元 LAD，< 0 为无叶）。
                cell.density = histream::surface_raster::resolvedLeafDensity(v.leafDensity, cell.leaf->density);
                cell.recollision = optics::calReCor(cell.leaf->lai);
            } else if (v.faceId == 5) cell.point.y += 0.5f;
            cell.emissivity = thermalAbsorptance(m);
            cell.spectral = m.spectralId;  // 2026-12-15
            cell.group = cell.mesh;
        }
        for (int k = 0; k < N; ++k) {
            float sum = 0;
            for (int j = 0; j < N; ++j) sum += reflection[j][k] = spherical(glm::dot(dirs[j], dirs[k]));
            for (int j = 0; j < N; ++j) reflection[j][k] /= sum;
        }
        constexpr size_t MiB = size_t{1} << 20;
        size_t budget = 512 * MiB;
        if (const char* arg = stream_engine::environment("STREAM_ENGINE_VOXEL_PATH_CACHE_MB")) {
            size_t mb = 0;
            const auto end = arg + std::char_traits<char>::length(arg);
            const auto parsed = std::from_chars(arg, end, mb);
            if (parsed.ec == std::errc{} && parsed.ptr == end && mb <= std::numeric_limits<size_t>::max() / MiB)
                budget = mb * MiB;
            else std::cerr << "VoxelEB CPU: invalid path cache size; using 512 MiB\n";
        }
        std::atomic<size_t> freeBytes{budget};
        // 原子扣减共享缓存预算；余额不足时不保留该行。
        const auto keep = [&](std::unique_ptr<Row>& slot, std::unique_ptr<Row> row) {
            const size_t bytes = sizeof(Row) + row->terms.capacity() * sizeof(Term);
            auto available = freeBytes.load(std::memory_order_relaxed);
            while (available >= bytes) {
                if (freeBytes.compare_exchange_weak(available, available - bytes, std::memory_order_relaxed)) {
                    slot = std::move(row);
                    return;
                }
            }
        };
        each([&](size_t i) {
            auto row = std::make_unique<Row>();
            build(i, *row, false);
            // Preserve the sparse side hits separately: their sources depend
            // on the preceding incident field, before parallel gather writes it.
            for (int k = 0; k < N; ++k) {
                const auto face = row->paths[k].face;
                if (face && std::abs(face) != 2)
                    sideHits[i].push_back({k, row->terms[row->paths[k+1].begin-1].cell, face, 0.f});
            }
            keep(sw[i], std::move(row));
            if (freeBytes.load(std::memory_order_relaxed) >= sizeof(Row)) {
                auto thermal = std::make_unique<Row>();
                build(i, *thermal, true);
                keep(lw[i], std::move(thermal));
            }
        });
        std::cout << "VOXEL_PATH_CACHE\tbytes=" << budget - freeBytes.load() << "\tlimit=" << budget << std::endl;
    }

    // 优先返回对应波段的缓存行；未命中则在调用方的临时行重建。
    const Row& paths(size_t i, bool thermal, Row& scratch) const {
        const auto& cached = thermal ? lw[i] : sw[i];
        if (cached) return *cached;
        build(i, scratch, thermal);
        return scratch;
    }

    // 逐方向记录遮挡贡献与天空透过率，再归一化体元角度权重。
    void build(size_t i, Row& row, bool thermal) const {
        const auto& v = scene.m_voxelio->voxellinks[i];
        const auto& cell = cells[i];
        const bool rotate = thermal && (scene.voxelFlags & voxelflags::kDirRot);
        const auto rotation = rotate ? voxel::diffuseRotation(v.voxelId, scene.voxelFlags, 0, 0, v.faceId) : glm::mat3(1.f);
        float total = 0;
        for (int k = 0; k < N; ++k) {
            auto& path = row.paths[k];
            path.begin = static_cast<uint32_t>(row.terms.size());
            const auto d = thermal ? glm::normalize(rotation * dirs[k]) : dirs[k];
            row.weights[k] = cell.leaf ? (cell.leaf->lidfValid ? optics::CanopyProjection(*cell.leaf, d) : 1.f) : (std::max)(0.f, d.y);
            total += row.weights[k];
            if (!(row.weights[k] > 0)) continue;
            float gap = 1;
            int previous = cell.leaf ? int(i) : -1;
            const auto hit = rays.walk(cell.point, d, thermal ? 0.01f : 1.e-5f, cell.leaf ? -1 : int(i), &cells,
                [&](int id, glm::vec3 start, glm::vec3 end) {
                    if (id >= 0 || thermal) {
                        const float t = voxel::transmission(rays.grid, cells, scene.stepsize_surface, start, end);
                        if (id >= 0) previous = id;
                        if (previous >= 0 && t < 1) row.terms.push_back({previous, gap * (1-t)});
                        gap *= t;
                    } else {
                        // A free escape can still cross the receiver's own foliage.
                        // VNIR uses the source of each cell, TIR the last leaf emission.
                        struct Tail { const CanopyRadiation& rt; Row& row; float& gap; glm::vec3 d; } tail{*this, row, gap, d};
                        auto ray = voxel::indexRay(start, d);
                        ray.maxTime = 4096;
                        voxelrt::visitVoxelSegments(rays.grid, ray, &tail, [](void* p, const voxelrt::OccupiedVoxelHit& seg, double end) {
                            auto& a = *static_cast<Tail*>(p);
                            const auto& c = a.rt.cells.at(seg.index);
                            if (!c.leaf) return true;
                            const float t = std::exp(-c.density * optics::CanopyProjection(*c.leaf, a.d) * a.rt.scene.stepsize_surface * float(end-seg.time));
                            if (t < 1) a.row.terms.push_back({seg.index, a.gap * (1-t)});
                            a.gap *= t;
                            return true;
                        });
                    }
                    if (id < 0 && d.y > 0) path.sky = gap;
                    return gap >= 0.01f;
                });
            if (hit) {
                path.face = static_cast<int8_t>((hit->axis + 1) * hit->normalSign);
                row.terms.push_back({hit->index, gap});
            }
            require(row.terms.size() <= std::numeric_limits<uint32_t>::max(), "direction path index overflow");
        }
        row.paths[N].begin = static_cast<uint32_t>(row.terms.size());
        const float norm = (cell.leaf ? 2.f : 1.f) / (std::max)(total, 1.e-6f);
        for (auto& w : row.weights) w *= norm;
    }

    // Prepare material-only kernels once, rather than rebuilding 64x64 for
    // every cell. Paired directions share the transmission/reflection kernel.
    void groupKernel(Group& g, const CanopyCell& cell, glm::vec3 sun) const {
        const auto* leaf = cell.leaf;
        const auto& mesh = *cell.material;
        const glm::vec3 normal(0,1,0);
        const float strength = mesh.angularEffectStrength;
        float normalization = 0;
        for (int j = 0; j < N; ++j) {
            const auto out = dirs[j];
            if (!leaf) {
                if (out.y <= 0) continue;
                g.beam[j] = optics::backgroundReflectanceWeight(g.rho, sun, out, normal, strength);
                for (int k = 0; k < N; ++k) if (dirs[k].y > 0)
                    g.kernel[j][k] = optics::backgroundReflectanceWeight(g.rho, dirs[k], out, normal, strength) * dirs[k].y * (4.f/N);
                continue;
            }
            const float go = leaf->lidfValid ? (std::max)(leaf->diffuseG[j/2], 1.e-6f) : 1.f;
            for (int k = 0; k < N; ++k) {
                const float gi = leaf->lidfValid ? (std::max)(leaf->diffuseG[k/2], 1.e-6f) : 1.f;
                g.kernel[j][k] = (g.rho * reflection[j][k] + g.tau * reflection[j][k^1]) * (gi/go);
            }
            if (leaf->lidfValid) {
                const auto phase = optics::CanopyPhase(*leaf, sun, -out);
                g.beam[j] = (g.rho * phase.x + g.tau * (phase.x + phase.y)) * optics::CanopyProjection(*leaf, sun) / go;
                normalization += phase.x;
            } else {
                const float cosine = glm::dot(sun, out);
                g.beam[j] = g.rho * spherical(cosine) + g.tau * spherical(-cosine);
                normalization += spherical(cosine);
            }
        }
        if (leaf) {
            const float factor = (N/4.f) / ((std::max)(normalization, 1.e-12f) * (std::max)(sun.y, 0.001f));
            for (auto& b : g.beam) b *= factor;
        }
    }

    // Evaluate the rare non-horizontal ground hits before the next gather
    // overwrites incident[]. The common +Y path uses the material kernel.
    float sideSource(const Group& g, int id, int face, glm::vec3 outgoing, glm::vec3 sun, float direct) const {
        glm::vec3 n(0.f);
        n[std::abs(face) - 1] = face > 0 ? 1.f : -1.f;
        if (glm::dot(n, outgoing) < 0) n = -n;
        const float strength = cells[id].material->angularEffectStrength;
        float result = 0;
        for (int k = 0; k < N; ++k) {
            const float cosine = glm::dot(n, dirs[k]);
            if (cosine <= 0) continue;
            const float brdf = optics::backgroundReflectanceWeight(g.rho, dirs[k], outgoing, n, strength);
            result += incident[id][k] * brdf * cosine * (4.f / N);
        }
        if (direct > 0 && sun.y > 0.01f && glm::dot(n, sun) > 0)
            result += direct * glm::dot(n, sun) / sun.y * optics::backgroundReflectanceWeight(g.rho, sun, outgoing, n, strength);
        return result;
    }

    // 分组推进短波散射，累加直射、漫射及光合有效辐射分量。
    void shortwave(std::vector<CanopyState>& state) {
        const auto sun = glm::normalize(scene.light.direction);
        const bool beam = sun.y > solarCutoff;
        const auto& spectral = scene.m_meshio->fixedSpectrals;
        const auto& atom = scene.atomconds;
        const auto rin = scene.meteo.Rin;
        const int orders = scene.shortwaveScatteringOrders;
        std::fill(environment.begin(), environment.end(), 0.f);
        each([&](size_t i) {
            const auto& c = cells[i];
            auto& s = state[i];
            s.solar = s.direct = s.diffuse = s.directPar = s.diffusePar = s.skyDiffuse = 0;
            if (!beam) return;
            float gap = 1;
            const auto blocker = rays.walk(c.point, sun, 0.01f, -1, &cells, [&](int, glm::vec3 start, glm::vec3 end) {
                gap *= voxel::transmission(rays.grid, cells, scene.stepsize_surface, start, end);
                return gap > 1.e-4f;
            });
            s.solar = blocker ? 0.f : gap;
            const float projection = c.leaf ? optics::CanopyProjection(*c.leaf, sun) / (std::max)(sun.y, 0.05f) : 1.f;
            for (size_t k = 0; k < shortwaveBands; ++k) {
                const auto& m = spectral.at(size_t(c.spectral)*(shortwaveBands+1) + k);  // 2026-12-15：逐体元光谱行
                const float energy = rin * atom[k].direct * 0.001f * projection * (1.f-m.reflectance-m.transmittance);
                s.direct += energy;
                if (k <= 300) s.directPar += energy * atom[k].wavelength / 119.626565638697f;
            }
        });
        if (!(rin > 0)) return;
        const int width = std::clamp(scene.setting.n_jump, 1, int(shortwaveBands));
        // 2026-12-15：按分组（网格，或网格数 + 变体光谱行）而不是网格准备材质核；未启用逐列光谱时分组即网格，结果不变。
        size_t groupCount = scene.m_meshio->meshLinks.size();
        for (const auto& c : cells) if (c.material) groupCount = (std::max)(groupCount, c.group + 1);
        std::vector<Group> groups(groupCount);
        std::vector<const CanopyCell*> byMesh(groups.size());
        for (const auto& c : cells) if (c.material) byMesh[c.group] = &c;
        for (int first = 0; first < int(shortwaveBands); ) {
            const int end = (std::min)(first+width, first < 301 ? 301 : int(shortwaveBands));
            float direct = 0, sky = 0;
            for (int k = first; k < end; ++k) {
                direct += beam ? rin * 0.001f * atom[k].direct : 0;
                sky += rin * 0.001f * (atom[k].diffuse + (beam ? 0.f : atom[k].direct));
            }
            if (direct + sky <= 0) { first = end; continue; }
            for (size_t m = 0; m < groups.size(); ++m) {
                if (!byMesh[m]) continue;
                const auto& c = *byMesh[m];
                auto& g = groups[m];
                float flux = 0, absorb = 0;
                g.rho = g.tau = g.wavelength = 0;
                for (int k = first; k < end; ++k) {
                    const auto& mat = spectral.at(size_t(c.spectral)*(shortwaveBands+1) + k);
                    const float w = (std::max)(atom[k].direct + atom[k].diffuse, 0.f);
                    const float q = w / (std::max)(1.f, mat.reflectance + mat.transmittance);
                    g.rho += q * mat.reflectance;
                    g.tau += q * mat.transmittance;
                    const float a = w * (std::max)(1.f - mat.reflectance - mat.transmittance, 0.f);
                    g.wavelength += a * atom[k].wavelength;
                    absorb += a; flux += w;
                }
                require(flux > 0, "missing spectral weights");
                g.rho /= flux; g.tau /= flux;
                g.wavelength = absorb > 0 ? g.wavelength/absorb : atom[(first+end-1)/2].wavelength;
                g.gain = 1.f / (1.f - (std::min)(c.recollision * (g.rho+g.tau), 0.9f));
                g.invariant = c.leaf ? optics::leafSpectralInvariant(g.rho+g.tau, c.recollision) : 1.f;
                groupKernel(g, c, sun);
            }
            for (int order = 0; order <= orders; ++order) {
                if (order > 0) each([&](size_t i) {
                    const auto& g = groups[cells[i].group];
                    const float primary = order == 1 ? direct * state[i].solar : 0.f;
                    for (int j = 0; j < N; ++j) {
                        float source = 0;
                        for (int k = 0; k < N; ++k) source += incident[i][k] * g.kernel[j][k];
                        induced[i][j] = source + primary * g.beam[j];
                    }
                    for (auto& hit : sideHits[i]) {
                        const int id = hit.cell;
                        hit.source = sideSource(groups[cells[id].group], id, hit.face, -dirs[hit.direction], sun,
                                                order == 1 ? direct * state[id].solar : 0.f);
                    }
                });
                each([&](size_t i) {
                    Row scratch;
                    const auto& row = paths(i, false, scratch);
                    size_t sideIndex = 0;
                    const auto& g = groups[cells[i].group];
                    auto& s = state[i];
                    float radiation = 0;
                    for (int k = 0; k < N; ++k) {
                        float x = order ? 0 : row.paths[k].sky * sky;
                        if (order) for (size_t j = row.paths[k].begin; j < row.paths[k+1].begin; ++j) {
                            const auto& hit = row.terms[j];
                            const auto& path = row.paths[k];
                            const bool side = path.face && std::abs(path.face) != 2 && j+1 == row.paths[k+1].begin;
                            x += hit.weight * (side ? sideHits[i].at(sideIndex++).source : induced[hit.cell][k^1]);
                        }
                        incident[i][k] = x;
                        radiation += x * row.weights[k];
                    }
                    if (!order && first == 0 && sky > 0) s.skyDiffuse = radiation/sky;
                    if (order == orders) radiation *= g.gain;
                    if (order && g.invariant > 1.e-9f) for (size_t k = 0; k < sensorBand.size(); ++k)
                        if (sensorBand[k] >= first && sensorBand[k] < end)
                            environment[i * sensorBand.size() + k] += radiation / ((direct+sky)*g.invariant);
                    const float absorbed = radiation * (std::max)(1.f-g.rho-g.tau, 0.f);
                    s.diffuse += absorbed;
                    if (end <= 301) s.diffusePar += absorbed * g.wavelength / 119.626565638697f;
                });
            }
            first = end;
        }
    }
    // 先混合受光面与背阴面的热发射，再沿长波路径求各体元吸收量。
    void longwave(std::vector<CanopyState>& state) {
        each([&](size_t i) {
            const auto& s = state[i];
            emission[i] = optics::mix(leaf_bio::Stefen_Boltzmann(s.shadedK, 1), leaf_bio::Stefen_Boltzmann(s.sunlitK, 1), s.solar);
        });
        each([&](size_t i) {
            Row scratch;
            const auto& row = paths(i, true, scratch);
            float total = 0;
            for (int k = 0; k < N; ++k) {
                float value = row.paths[k].sky * scene.meteo.Rli;
                for (size_t j = row.paths[k].begin; j < row.paths[k+1].begin; ++j) {
                    const auto& term = row.terms[j];
                    const int face = row.paths[k].face;
                    // As in the thermal shader, a back-facing terminal facet
                    // emits only its shaded component, even under a sunlit cell.
                    const bool shaded = face && j+1 == row.paths[k+1].begin &&
                        face * scene.light.direction[std::abs(face) - 1] <= 0.f;
                    const float source = shaded ? leaf_bio::Stefen_Boltzmann(state[term.cell].shadedK, 1) : emission[term.cell];
                    value += term.weight * source;
                }
                total += value * row.weights[k];
            }
            state[i].longwave = total * cells[i].emissivity;
        });
    }
};
