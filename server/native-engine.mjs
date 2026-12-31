// 定位安装版和开发版共用的原生引擎程序。
import { existsSync } from 'node:fs'
import { join } from 'node:path'

// 按随包、Release、Debug 顺序枚举引擎位置。
export function nativeEngineCandidates(resourceRoot, modelRoot) {
  return [
    join(resourceRoot, 'engine', 'stream-engine.exe'),
    join(modelRoot, 'bin_x64', 'Release', 'stream-engine.exe'),
    join(modelRoot, 'bin_x64', 'Debug', 'stream-engine.exe')
  ]
}

// 返回首个存在的程序，均缺失时保留首选路径供报错。
export function resolveNativeEngine(candidates) {
  return candidates.find(existsSync) || candidates[0]
}
