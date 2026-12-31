// 光栅与光线查询共用无向边表：调用方提供片元记录、周期标记、统计与边缓冲。
// pc.raster.w 必须是 2 的幂，以便用掩码实现线性探测的环绕。

// 作用：64 位边键的异或-乘法混合哈希（类 MurmurHash3 终结步），折叠为 32 位散列值，由调用方按容量取槽号。
uint hashKey(uint64_t key)
{
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdul;
    key ^= key >> 33;
    return uint(key) ^ uint(key >> 32);
}

// 作用：向无向边哈希表累加 weight（射线数）；键按（小, 大）排序，A–B 与 B–A 同键。
// 副作用：对 edgeKeys 做 atomicCompSwap、对 edgeCounts 做 atomicAdd；
// 探测超限则 statistics[1] += 1，由主机发现并处理。
void addEdge(uint sideA, uint sideB, uint weight)
{
    // A facet seeing its own periodic replica links its two sides (2f, 2f+1),
    // which is a valid edge; only an identical side pair is skipped.
    if (weight == 0u || sideA == sideB) {
        return;
    }

    const uint lo = min(sideA, sideB);
    const uint hi = max(sideA, sideB);
    const uint64_t key = (uint64_t(lo) << 32) | uint64_t(hi);
    const uint mask = pc.raster.w - 1u;
    uint slot = hashKey(key) & mask;

    // Bounded linear probing: a nearly full table must report hashOverflow
    // rather than scan the whole table per insert and trip the GPU watchdog.
    const uint probes = min(pc.raster.w, 4096u);
    for (uint probe = 0u; probe < probes; ++probe) {
        const uint64_t previous = atomicCompSwap(edgeKeys[slot], EMPTY_KEY, key);
        if (previous == EMPTY_KEY || previous == key) {
            atomicAdd(edgeCounts[slot], weight);
            return;
        }
        slot = (slot + 1u) & mask;
    }
    atomicAdd(statistics[1], 1u);
}

// 去除副本位，使同一面元在所有瓦片中共用侧编号。
uint sideOf(FragmentRecord record) { return record.cameraSide & ~REPLICA_BIT; }
// 中心瓦片贡献一个接收权重；周期副本只参与遮挡和发射。
uint centralWeight(FragmentRecord record) { return (record.cameraSide & REPLICA_BIT) == 0u ? 1u : 0u; }
