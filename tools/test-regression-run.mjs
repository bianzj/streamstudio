import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'

const runner = fileURLToPath(new URL('./regression/run.mjs', import.meta.url))
const caseName = 'frt_crop'

function workspace(t) {
  const work = mkdtempSync(join(tmpdir(), 'streamstudio-regression-'))
  t.after(() => rmSync(work, { recursive: true, force: true }))
  return work
}

test('regression runner reports failure when an engine cannot start', (t) => {
  const work = workspace(t)
  const input = join(work, 'cases', caseName, 'input')
  mkdirSync(input, { recursive: true })
  const original = { format: 'stream-engine-project', configuration: {} }
  writeFileSync(join(input, 'project.json'), JSON.stringify(original))

  const run = spawnSync(process.execPath, [runner, work, 'current', '--engine', join(work, 'missing'), caseName],
    { encoding: 'utf8' })
  assert.equal(run.status, 1, run.stderr || run.stdout)
  const runRoot = join(work, 'runs', 'current')
  const summaryPath = readdirSync(runRoot).find((name) => name.startsWith('_summary_'))
  const summary = JSON.parse(readFileSync(join(runRoot, summaryPath), 'utf8'))
  const result = JSON.parse(readFileSync(join(runRoot, caseName, 'result.json'), 'utf8'))
  assert.deepEqual(summary, [result])
  assert.match(result.exitCode, /^spawn-error:/)
  const transient = JSON.parse(readFileSync(join(runRoot, caseName, 'project.json'), 'utf8'))
  assert.equal(transient.format, undefined, 'both engine generations accept the untagged scene shape')
  assert.deepEqual(JSON.parse(readFileSync(join(input, 'project.json'), 'utf8')), original)
})

test('regression runner fails when no requested input has been prepared', (t) => {
  const work = workspace(t)
  mkdirSync(join(work, 'runs', 'current'), { recursive: true })
  const selected = spawnSync(process.execPath, [runner, work, 'current', caseName], { encoding: 'utf8' })
  assert.equal(selected.status, 1, selected.stderr || selected.stdout)
  assert.match(selected.stderr, /case not prepared: frt_crop/)

  const all = spawnSync(process.execPath, [runner, work, 'current'], { encoding: 'utf8' })
  assert.equal(all.status, 1)
  assert.match(all.stderr, /no prepared cases/)
})
