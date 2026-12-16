// ==========================================================================
// 文件：tools/regression/tiff.mjs
// 功能：回归比较用的 GeoTIFF 读取器。2026-12-16 起实现只保留一份，在 server/float-tiff.mjs（服务端三维场景反演共用），
//   这里转出同一函数，用法不变：import { readFloatTiff } from './tiff.mjs'; const { width, height, bands, data } = readFloatTiff(path)
//   data 为 Float32Array，布局 [band][row][column]。
// ==========================================================================
export { readFloatTiff } from '../../server/float-tiff.mjs'
