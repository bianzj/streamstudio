// Backward Euler on the FacetEB finite-volume grid. Eliminate from indoors
// outwards. Each remaining column draws Y*(T_above - target); computing Y
// directly avoids subtracting nearly equal fluxes for thin surface layers.
// vec2 states are (sunlit, shaded), temperatures in Celsius, inward G positive.
// 先使用温度历史的内联空间，超出容量的墙层转到扩展区。
uint wallCellIndex(uint start, uint tail, uint i)
{
    const uint inlineCount = TLAST_STRIDE - 1u;
    return i < inlineCount ? start + i : tail + (i - inlineCount);
}

// In budget only Y is needed. Only updateTp commits the new profile, once
// per node; evapo iterates against the same transferred previous state.
vec3 buildingWallResponse(uint id, uint bio, float dt)
{
    float Y = soilSets[bio].wallIndoorG;
    vec2 target = vec2(soilSets[bio].wallIndoorC);
#ifndef WALL_SLOPE_ONLY
    uint start = id * TLAST_STRIDE;
    uint meta = start + TLAST_STRIDE - 1u;
    uint tail = uint(voxelTlasts[meta].sunlit) + (uint(voxelTlasts[meta].shaded) << 16u);
    float oldFraction = voxelTempes[id].solarFraction;
    float fraction = clamp(voxelDirs[id].solar, 0.0, 1.0);
#endif
#ifdef WALL_COMMIT
    vec3 response[60];
#endif
    for (int i = soilSets[bio].wallCells - 1; i >= 0; --i) {
        float storage = soilSets[bio].wallCapacity[i] / dt;
        float g = soilSets[bio].wallConductance[i];
        float total = storage + Y;
        float weight = total / (g + total);
#ifndef WALL_SLOPE_ONLY
        uint k = wallCellIndex(start, tail, uint(i));
        vec2 previous = vec2(voxelTlasts[k].sunlit, voxelTlasts[k].shaded);
        previous = sunlitStateTransfer(previous, oldFraction, fraction);
        target = mix(target, previous, storage / total);
#endif
        Y = g * weight;
#ifdef WALL_COMMIT
        response[i] = vec3(target, weight);
#endif
    }
#ifdef WALL_COMMIT
    vec2 above = vec2(voxelTempes[id].sunlit, voxelTempes[id].shaded) - 273.15;
    for (int i = 0; i < soilSets[bio].wallCells; ++i) {
        above = mix(above, response[i].xy, response[i].z);
        uint k = wallCellIndex(start, tail, uint(i));
        voxelTlasts[k].sunlit = above.x;
        voxelTlasts[k].shaded = above.y;
    }
    voxelTempes[id].solarFraction = fraction;
#endif
    return vec3(target, Y);
}
