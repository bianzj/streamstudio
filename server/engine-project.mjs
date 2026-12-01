export const SEPROJECT_FILE = 'seproject.json'
export const SEPROJECT_FORMAT = 'stream-engine-project'

export function stringifyEngineProject(mode, modes) {
  return JSON.stringify({ format: SEPROJECT_FORMAT, schemaVersion: 1, mode, modes }, null, 2) + '\n'
}
