// ==========================================================================
// 文件：server/solar-overpass.mjs
// 功能：由经纬度与目标太阳天顶角/方位角估算 UTC 过境时刻（像元引擎 overpass 必填，三维工程只给太阳角时用它对齐）。
//   2026-12-16 从 tools/run-multiscale-rt.mjs 移出，三尺度调度与三维场景反演共用这一份。
// 做法：在代表日（年积日 227，8 月 15 日）上按 Spencer 赤纬公式逐分钟扫当地太阳时（上午/下午按方位角 > 180° 判断），
//   取天顶角最接近目标的时刻，再按经度换成 UTC。只用于几何对齐，不考虑均时差。
// ==========================================================================
export function estimateOverpassUtc(latDeg, lonDeg, targetSzaDeg, targetSaaDeg, year = 2019) {
  const doy = 227 // 2019-08-15（晴夏代表日）
  const gamma = (2 * Math.PI * (doy - 1)) / 365
  const decl = 0.006918 - 0.399912 * Math.cos(gamma) + 0.070257 * Math.sin(gamma)
    - 0.006758 * Math.cos(2 * gamma) + 0.000907 * Math.sin(2 * gamma)
    - 0.002697 * Math.cos(3 * gamma) + 0.00148 * Math.sin(3 * gamma)
  const lat = (latDeg * Math.PI) / 180
  const afternoon = Number(targetSaaDeg) > 180
  let bestMinute = 12 * 60
  let bestErr = Infinity
  for (let localMin = 6 * 60; localMin <= 18 * 60; localMin += 1) {
    if (afternoon && localMin < 12 * 60) continue
    if (!afternoon && localMin > 12 * 60) continue
    const ha = ((localMin / 60 - 12) * 15 * Math.PI) / 180
    const cosZ = Math.sin(lat) * Math.sin(decl) + Math.cos(lat) * Math.cos(decl) * Math.cos(ha)
    const sza = (Math.acos(Math.max(-1, Math.min(1, cosZ))) * 180) / Math.PI
    const err = Math.abs(sza - targetSzaDeg)
    if (err < bestErr) { bestErr = err; bestMinute = localMin }
  }
  // 当地太阳时转 UTC（分钟）
  let utcMin = Math.round(bestMinute - lonDeg * 4)
  let dayOffset = 0
  while (utcMin < 0) { utcMin += 1440; dayOffset -= 1 }
  while (utcMin >= 1440) { utcMin -= 1440; dayOffset += 1 }
  const date = new Date(Date.UTC(year, 7, 15 + dayOffset, Math.floor(utcMin / 60), utcMin % 60, 0))
  return date.toISOString().replace(/\.\d{3}Z$/, 'Z')
}
