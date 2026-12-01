import { existsSync } from 'node:fs'
import { join } from 'node:path'

export function nativeEngineCandidates(resourceRoot, modelRoot) {
  return [
    join(resourceRoot, 'engine', 'stream-engine.exe'),
    join(modelRoot, 'bin_x64', 'Release', 'stream-engine.exe'),
    join(modelRoot, 'bin_x64', 'Debug', 'stream-engine.exe')
  ]
}

export function resolveNativeEngine(candidates) {
  return candidates.find(existsSync) || candidates[0]
}
