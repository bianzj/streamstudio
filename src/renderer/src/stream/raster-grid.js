// 2026-12-15：高光谱阈值（波段数超过它即按“多波段”处理）：服务端分地类统计只算代表波段、前端不自动统计、
//   波段表折叠，三处同值（与引擎 writeTiff 改按波段存储的阈值 24 一致）。
export const MANY_BANDS = 24

// Integer offset of a source pixel in the reference raster. Equal CRS and
// affine axes are required because class codes must never be interpolated.
export function rasterGridOffset(reference, source) {
  if (!reference?.crs || reference.crs !== source?.crs || !reference.affine || !source.affine) return null
  const [originX, xx, xy, originY, yx, yy] = reference.affine
  const [sourceX, sx, sxy, sourceY, syx, sy] = source.affine
  const axisScale = Math.max(Math.abs(xx), Math.abs(xy), Math.abs(yx), Math.abs(yy))
  if (Math.max(Math.abs(xx - sx), Math.abs(xy - sxy), Math.abs(yx - syx), Math.abs(yy - sy)) > axisScale * 1e-10) return null
  const determinant = xx * yy - xy * yx
  if (!determinant) return null
  const deltaX = sourceX - originX, deltaY = sourceY - originY
  const column = (deltaX * yy - deltaY * xy) / determinant
  const row = (deltaY * xx - deltaX * yx) / determinant
  const x = Math.round(column), y = Math.round(row)
  if (!Number.isSafeInteger(x) || !Number.isSafeInteger(y) || Math.abs(x - column) > 1e-6 || Math.abs(y - row) > 1e-6) return null
  return { column: x, row: y }
}
