// ==========================================================================
// 文件：scene-loader.js
// 功能：把 project.json 描述的场景对象加载成 Three.js 预览场景（编辑器 3D 视图），
//       并驱动预览动画（水面、火焰、随机游走物体）。预览只用于所见即所得，不参与计算。
// 主要模块：
//   1. 位置文件解析与抽样：positionsFromText、samplePlacements（上限 PREVIEW_INSTANCE_LIMIT）
//   2. 程序化预览纹理（createPreviewTexture）与工程图片纹理缓存（loadImageTexture、invalidateImageTextures）
//   3. 材质与 UV：sceneMaterial、opaqueMaterial、applyProjectedUvs、previewSpectrum
//   4. 水面与火焰着色器：waterMaterial、ellipseWaterGeometry、generatedWaterPreview、fireVolume
//   5. 基本体与 DEM 地形：primitive、terrainHeight、groundedPreviewPlacement
//   6. 随机游走：attachRandomMovement、updateSceneDynamics（每帧）
//   7. 场景加载入口 loadXmlScene（读位置/OBJ → 建对象 → 摆放到世界）
// 数据流：config（工程配置）+ api.readText（位置文件、OBJ）→ loadXmlScene → world（THREE.Group）
// 关系：依赖 project-schema.js 的 isGroundedObject/groundedPlacementHeight；api 由 web-api.js 提供
// 约定：位置文件 x = 北向、y = 东向、z = 高度（m），角度为度；Three.js 世界 X ← x、Z ← y、Y 向上；
//       场景整体缩放到不超过 45 个世界单位（sceneScale）
// ==========================================================================

import * as THREE from 'three'
import { OBJLoader } from 'three/addons/loaders/OBJLoader.js'
import { groundedPlacementHeight, isGroundedObject } from './project-schema.js'

// 工程图像地址的构造函数；main.js 换成 webApi.projectImageUrl（带当前工程路径，2026-12-05）。
// 本模块不直接引用 web-api.js，保持可在 Node 测试中导入。
let projectImageUrl = (fileName) => `/api/project/image?path=${encodeURIComponent(fileName)}`
// 注入工程图像地址构造器，仅在传入函数时替换现有实现。
export function setProjectImageUrl(builder) { if (typeof builder === 'function') projectImageUrl = builder }

// 预览中每个实例化物体最多绘制的实例数（超出时由 samplePlacements 均匀抽样）
const PREVIEW_INSTANCE_LIMIT = 5000

// 作用：解析位置文本，每行 "x y z [scale [rotation]]"（空白或逗号分隔），忽略空行与 #、// 注释行。
// 输出：{ x, y, z, scale, rotation, sourceIndex }；缺省 scale = 1、rotation = 0，坐标缺省为 0。
// 说明：sourceIndex 是过滤注释/空行之后的序号；rotation 单位为度（loadXmlScene 用 degToRad 转换后绕 Y 轴取负号旋转，
//   引擎 scene.cpp 的旋转面积计算也按 rotationDegrees 处理）。
function positionsFromText(content) {
  return String(content).replace(/^\uFEFF/, '').split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line && !line.startsWith('#') && !line.startsWith('//'))
    .map((line, sourceIndex) => {
      const values = line.split(/[\s,]+/).map(Number)
      return { x: values[0] || 0, y: values[1] || 0, z: values[2] || 0, scale: Number.isFinite(values[3]) ? values[3] : 1, rotation: Number.isFinite(values[4]) ? values[4] : 0, sourceIndex }
    })
}

// 作用：位置过多时按等间隔取样到 limit 个（取每段中点），保持预览分布均匀、数量可控。
function samplePlacements(placements, limit = PREVIEW_INSTANCE_LIMIT) {
  if (placements.length <= limit) return placements
  const step = placements.length / limit
  return Array.from({ length: limit }, (_, index) =>
    placements[Math.min(placements.length - 1, Math.floor((index + 0.5) * step))])
}

// 作用：递归释放 three.js 对象树的几何体与材质（GPU 资源），纹理由各自缓存管理。
function dispose(root) {
  root.traverse((child) => {
    child.geometry?.dispose?.()
    if (Array.isArray(child.material)) child.material.forEach((material) => material.dispose?.())
    else child.material?.dispose?.()
  })
}

// 作用：按物体类型名（子串匹配，不区分大小写）返回预览用的缺省颜色（0xRRGGBB）；默认为植被绿。
function colorFor(type) {
  const value = String(type || '').toLowerCase()
  if (value.includes('fire')) return 0xff6a18
  if (value.includes('fog')) return 0xc8d3dc
  if (value.includes('human')) return 0x3d6fd6
  if (value.includes('vehicle')) return 0xd69b32
  if (value.includes('ship')) return 0x547a94
  if (value.includes('water')) return 0x3d8eaa
  if (value.includes('build')) return 0x7e8580
  if (value.includes('soil')) return 0x756247
  return 0x3f9568
}

// 程序化预览纹理缓存：键为纹理预设名，同一预设只生成一次 512×512 画布纹理
const previewTextureCache = new Map()

// 作用：带种子的伪随机数发生器（mulberry32 风格），返回 [0,1) 的生成函数。
// 目的：同一预设每次生成的纹理图案一致，预览不随刷新抖动。
function seededTextureRandom(seed) {
  let value = seed >>> 0
  return () => {
    value += 0x6D2B79F5
    let result = value
    result = Math.imul(result ^ result >>> 15, result | 1)
    result ^= result + Math.imul(result ^ result >>> 7, result | 61)
    return ((result ^ result >>> 14) >>> 0) / 4294967296
  }
}

// 作用：在 512×512 画布上随机撒 count 个小椭圆斑点（颜色从 colors 中取），用于纹理的颗粒感。
function drawNoise(ctx, random, count, colors, radius = 2) {
  for (let index = 0; index < count; index += 1) {
    ctx.fillStyle = colors[Math.floor(random() * colors.length)]
    const size = Math.max(.4, random() * radius)
    ctx.beginPath()
    ctx.ellipse(random() * 512, random() * 512, size, size * (.5 + random()), random() * Math.PI, 0, Math.PI * 2)
    ctx.fill()
  }
}

// 作用：按预设名程序化绘制 512×512 的预览纹理，并包装为可重复平铺的 CanvasTexture。
// 输入：preset（如 solar-panel、red-brick、gravel、stone-wall、roof-tile、wood、grass、canvas、
//       camouflage-*、stripes、shade-net、metal；plaster 为米白抹灰底色；其余未识别的预设名统一画灰色（#aaa79e）
//       颗粒底，不另区分具体材质）。
// 说明：这只是视觉预览，不参与辐射/能量平衡计算；种子由预设名哈希得到，结果可复现。
function createPreviewTexture(preset) {
  if (previewTextureCache.has(preset)) return previewTextureCache.get(preset)
  const canvas = document.createElement('canvas')
  canvas.width = canvas.height = 512
  const ctx = canvas.getContext('2d')
  const random = seededTextureRandom([...preset].reduce((sum, char) => sum * 31 + char.charCodeAt(0), 2166136261))

  // 步骤 1：按预设名分支绘制底色与图案（各分支只用 canvas 2D API，随机数来自固定种子）
  if (preset === 'solar-panel') {
    const gradient = ctx.createLinearGradient(0, 0, 512, 512)
    gradient.addColorStop(0, '#071a32'); gradient.addColorStop(.5, '#0d3159'); gradient.addColorStop(1, '#061528')
    ctx.fillStyle = gradient; ctx.fillRect(0, 0, 512, 512)
    ctx.strokeStyle = 'rgba(188,220,242,.72)'; ctx.lineWidth = 4
    for (let x = 0; x <= 512; x += 64) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 512); ctx.stroke() }
    for (let y = 0; y <= 512; y += 128) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke() }
    ctx.strokeStyle = 'rgba(235,247,255,.28)'; ctx.lineWidth = 2
    for (let x = 8; x < 512; x += 16) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 512); ctx.stroke() }
    drawNoise(ctx, random, 500, ['rgba(95,166,215,.10)', 'rgba(255,255,255,.08)'], 1.2)
  } else if (preset === 'red-brick') {
    ctx.fillStyle = '#d7c8b8'; ctx.fillRect(0, 0, 512, 512)
    const rowHeight = 64, mortar = 6, brickWidth = 128
    for (let row = -1; row < 9; row += 1) {
      const offset = row % 2 ? -brickWidth / 2 : 0
      for (let column = -1; column < 6; column += 1) {
        const x = offset + column * brickWidth + mortar / 2
        const y = row * rowHeight + mortar / 2
        const red = 116 + Math.round(random() * 48)
        const green = 43 + Math.round(random() * 28)
        const blue = 30 + Math.round(random() * 20)
        ctx.fillStyle = `rgb(${red},${green},${blue})`
        ctx.fillRect(x, y, brickWidth - mortar, rowHeight - mortar)
        ctx.fillStyle = 'rgba(255,210,174,.07)'
        ctx.fillRect(x + 4, y + 4, brickWidth - mortar - 8, 5)
      }
    }
    drawNoise(ctx, random, 1500, ['rgba(35,12,8,.11)', 'rgba(255,225,190,.08)'], 1.7)
  } else if (preset === 'gravel') {
    ctx.fillStyle = '#77756f'; ctx.fillRect(0, 0, 512, 512)
    drawNoise(ctx, random, 7000, ['#4d4d4a', '#60605c', '#85827a', '#aaa69c', '#6e675e', '#928a7e'], 4.2)
  } else if (preset === 'stone-wall') {
    ctx.fillStyle = '#b7aa94'; ctx.fillRect(0, 0, 512, 512)
    for (let row = 0; row < 7; row += 1) {
      let x = row % 2 ? -45 : -5
      const y = row * 78
      while (x < 512) {
        const width = 70 + random() * 80
        ctx.fillStyle = ['#8e897b', '#aaa08d', '#79776e', '#b8aa91'][Math.floor(random() * 4)]
        ctx.strokeStyle = '#d0c4b1'; ctx.lineWidth = 7
        ctx.beginPath()
        ctx.roundRect(x, y + random() * 7, width, 67 + random() * 8, 9)
        ctx.fill(); ctx.stroke(); x += width - 1
      }
    }
    drawNoise(ctx, random, 1000, ['rgba(35,31,26,.12)', 'rgba(255,255,255,.1)'], 1.8)
  } else if (preset === 'roof-tile') {
    ctx.fillStyle = '#6f2d23'; ctx.fillRect(0, 0, 512, 512)
    for (let row = -1; row < 9; row += 1) {
      const y = row * 68
      for (let column = -1; column < 10; column += 1) {
        const x = column * 60 + (row % 2 ? 30 : 0)
        ctx.fillStyle = ['#9f4934', '#ad553b', '#87402f', '#b85b3d'][Math.floor(random() * 4)]
        ctx.strokeStyle = '#57251d'; ctx.lineWidth = 4
        ctx.beginPath(); ctx.roundRect(x, y, 64, 76, [5, 5, 24, 24]); ctx.fill(); ctx.stroke()
      }
    }
  } else if (preset === 'wood') {
    ctx.fillStyle = '#855a38'; ctx.fillRect(0, 0, 512, 512)
    for (let x = 0; x < 512; x += 32) {
      ctx.fillStyle = x % 64 ? 'rgba(58,31,15,.18)' : 'rgba(226,175,112,.12)'
      ctx.fillRect(x, 0, 5 + random() * 9, 512)
    }
    for (let index = 0; index < 90; index += 1) {
      ctx.strokeStyle = 'rgba(48,25,13,.18)'; ctx.lineWidth = 1 + random() * 2
      const y = random() * 512
      ctx.beginPath(); ctx.moveTo(0, y); ctx.bezierCurveTo(150, y + random() * 18, 360, y - random() * 18, 512, y + random() * 8); ctx.stroke()
    }
  } else if (preset === 'grass') {
    ctx.fillStyle = '#567343'; ctx.fillRect(0, 0, 512, 512)
    drawNoise(ctx, random, 9000, ['#344f2f', '#66834c', '#789459', '#455f36', '#92a867'], 2.4)
  } else if (preset === 'canvas') {
    ctx.fillStyle = '#58613d'; ctx.fillRect(0, 0, 512, 512)
    for (let y = 0; y < 512; y += 4) { ctx.fillStyle = y % 8 ? 'rgba(20,24,10,.10)' : 'rgba(230,235,200,.06)'; ctx.fillRect(0, y, 512, 2) }
    for (let x = 0; x < 512; x += 4) { ctx.fillStyle = x % 8 ? 'rgba(20,24,10,.08)' : 'rgba(230,235,200,.05)'; ctx.fillRect(x, 0, 2, 512) }
    drawNoise(ctx, random, 900, ['rgba(30,34,18,.10)', 'rgba(210,214,170,.07)'], 6)
  } else if (preset === 'camouflage-woodland' || preset === 'camouflage-desert') {
    const palette = preset === 'camouflage-woodland'
      ? ['#5a6234', '#33401f', '#6e5232', '#1e1f19']
      : ['#c8b183', '#a88d5f', '#83704c', '#dccaa0']
    ctx.fillStyle = palette[0]; ctx.fillRect(0, 0, 512, 512)
    for (const color of palette.slice(1)) {
      ctx.fillStyle = color
      for (let blob = 0; blob < 7; blob += 1) {
        let x = random() * 512, y = random() * 512
        for (let step = 0; step < 14; step += 1) {
          const radius = 14 + random() * 26
          x += (random() - .5) * 46; y += (random() - .5) * 30
          // Draw wrapped copies so the pattern tiles without seams.
          for (const dx of [-512, 0, 512]) for (const dy of [-512, 0, 512]) {
            ctx.beginPath(); ctx.ellipse(x + dx, y + dy, radius * 1.4, radius, random() * Math.PI, 0, Math.PI * 2); ctx.fill()
          }
        }
      }
    }
  } else if (preset === 'camouflage-digital') {
    const palette = ['#5c683e', '#3a4628', '#7c7050', '#24261e']
    for (let y = 0; y < 512; y += 32) {
      for (let x = 0; x < 512; x += 32) {
        const cluster = Math.sin(x * 0.021 + y * 0.013) + Math.cos(x * 0.009 - y * 0.024) + random() * 1.4
        ctx.fillStyle = palette[Math.min(3, Math.max(0, Math.floor(cluster + 1.6)))]
        ctx.fillRect(x, y, 32, 32)
      }
    }
  } else if (preset === 'stripes') {
    for (let x = 0; x < 512; x += 64) {
      ctx.fillStyle = (x / 64) % 2 ? '#e8e8e4' : '#5a5f66'
      ctx.fillRect(x, 0, 64, 512)
    }
    drawNoise(ctx, random, 1200, ['rgba(0,0,0,.05)', 'rgba(255,255,255,.06)'], 1.4)
  } else if (preset === 'shade-net') {
    // Semi-opaque weave behind the strands keeps the net visible once mipmapping
    // averages the 5 mm strands away at viewing distance.
    ctx.clearRect(0, 0, 512, 512)
    ctx.fillStyle = 'rgba(29,33,31,.55)'; ctx.fillRect(0, 0, 512, 512)
    ctx.strokeStyle = '#1d211f'; ctx.lineWidth = 9
    for (let x = 0; x <= 512; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 512); ctx.stroke() }
    ctx.lineWidth = 6
    for (let y = 0; y <= 512; y += 16) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke() }
  } else if (preset === 'metal') {
    const gradient = ctx.createLinearGradient(0, 0, 512, 0)
    gradient.addColorStop(0, '#515b61'); gradient.addColorStop(.48, '#98a2a6'); gradient.addColorStop(.55, '#626d72'); gradient.addColorStop(1, '#394349')
    ctx.fillStyle = gradient; ctx.fillRect(0, 0, 512, 512)
    for (let y = 0; y < 512; y += 16) { ctx.fillStyle = 'rgba(255,255,255,.055)'; ctx.fillRect(0, y, 512, 2) }
    drawNoise(ctx, random, 650, ['rgba(18,24,27,.12)', 'rgba(255,255,255,.11)'], 1.5)
  } else {
    ctx.fillStyle = preset === 'plaster' ? '#ddd8ca' : '#aaa79e'; ctx.fillRect(0, 0, 512, 512)
    drawNoise(ctx, random, 4200, preset === 'plaster'
      ? ['rgba(115,105,90,.08)', 'rgba(255,255,255,.15)']
      : ['rgba(65,63,59,.09)', 'rgba(255,255,255,.13)'], 2.2)
    for (let index = 0; index < 20; index += 1) {
      ctx.strokeStyle = 'rgba(70,66,59,.05)'; ctx.lineWidth = 1 + random() * 3
      ctx.beginPath(); ctx.moveTo(random() * 512, random() * 512); ctx.lineTo(random() * 512, random() * 512); ctx.stroke()
    }
  }

  // 步骤 2：转成 sRGB、可重复平铺的纹理并缓存；anisotropy = 4 改善斜视角下的清晰度
  const texture = new THREE.CanvasTexture(canvas)
  texture.colorSpace = THREE.SRGBColorSpace
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping
  texture.anisotropy = 4
  texture.needsUpdate = true
  previewTextureCache.set(preset, texture)
  return texture
}

// 图片纹理缓存：键为工程相对路径，值为 THREE.Texture（用于类别纹理等预览）
const imageTextureCache = new Map()

// Keys are project-relative paths, so the cache must be dropped whenever the
// project changes or a texture file is re-imported under the same name.
export function invalidateImageTextures(fileName) {
  for (const [key, texture] of [...imageTextureCache]) {
    if (fileName !== undefined && key !== fileName) continue
    imageTextureCache.delete(key)
    texture.dispose()
  }
}

// Class-texture preview: the same PNG and the same projection as the solver
// (row 0 at v = 0, hence flipY = false; nearest texels keep class edges).
function loadImageTexture(fileName) {
  if (!imageTextureCache.has(fileName)) {
    const texture = new THREE.TextureLoader().load(
      projectImageUrl(fileName),
      undefined,
      undefined,
      () => { if (imageTextureCache.get(fileName) === texture) imageTextureCache.delete(fileName) }
    )
    texture.colorSpace = THREE.SRGBColorSpace
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping
    texture.flipY = false
    texture.magFilter = THREE.NearestFilter
    imageTextureCache.set(fileName, texture)
  }
  return imageTextureCache.get(fileName)
}

// 作用：为预览找到网格对应的光谱配置。
// 匹配：先按 mesh/父节点/材质名（小写）在 item.meshes 里找绑定的 spectralName，
//       找不到则用 item.spectralName，再到 config.spectra 里按名字取；找不到返回 undefined。
function previewSpectrum(item, mesh, config) {
  const names = [mesh.name, mesh.parent?.name, mesh.material?.name].filter(Boolean).map((name) => String(name).toLowerCase())
  const binding = (item.meshes || []).find((candidate) => names.includes(String(candidate.name || '').toLowerCase()))
  const spectralName = binding?.spectralName || item.spectralName
  return (config?.spectra || []).find((spectrum) => spectrum.name === spectralName)
}

// 作用：给几何体生成“三向投影”UV（triplanar 式的盒投影），使纹理按世界尺寸平铺。
// 输入：repeatSize 为纹理重复一次对应的几何长度（与场景长度单位相同），缺省 2，下限 0.05；
// 输出：非索引几何体（顶点按三角形独立），uv = 投影坐标 / repeatSize。
// 说明：每个三角形按法向分量最大的轴选投影面（x 主导用 z-y，y 主导用 x-z，否则 x-y），
//       因此同一三角形的三个顶点用同一投影面，不会在三角形内部撕裂。
function applyProjectedUvs(geometry, repeatSize) {
  if (!geometry?.attributes?.position) return geometry
  let result = geometry
  if (geometry.index) {
    result = geometry.toNonIndexed()
    geometry.dispose()
  }
  const position = result.attributes.position
  const uv = new Float32Array(position.count * 2)
  const scale = 1 / Math.max(.05, Number(repeatSize) || 2)
  for (let index = 0; index + 2 < position.count; index += 3) {
    const ax = position.getX(index), ay = position.getY(index), az = position.getZ(index)
    const bx = position.getX(index + 1), by = position.getY(index + 1), bz = position.getZ(index + 1)
    const cx = position.getX(index + 2), cy = position.getY(index + 2), cz = position.getZ(index + 2)
    const abx = bx - ax, aby = by - ay, abz = bz - az
    const acx = cx - ax, acy = cy - ay, acz = cz - az
    const nx = Math.abs(aby * acz - abz * acy)
    const ny = Math.abs(abz * acx - abx * acz)
    const nz = Math.abs(abx * acy - aby * acx)
    for (let vertex = index; vertex < index + 3; vertex += 1) {
      const x = position.getX(vertex), y = position.getY(vertex), z = position.getZ(vertex)
      if (nx >= ny && nx >= nz) { uv[vertex * 2] = z * scale; uv[vertex * 2 + 1] = y * scale }
      else if (ny >= nz) { uv[vertex * 2] = x * scale; uv[vertex * 2 + 1] = z * scale }
      else { uv[vertex * 2] = x * scale; uv[vertex * 2 + 1] = y * scale }
    }
  }
  result.setAttribute('uv', new THREE.BufferAttribute(uv, 2))
  return result
}

// 作用：创建强制不透明的标准材质（关闭混合/alphaToCoverage，开启深度读写），
//       保证预览中的遮挡关系正确；alphaTest 可由调用方指定（镂空叶片等）。
function opaqueMaterial(parameters = {}) {
  return new THREE.MeshStandardMaterial({
    ...parameters,
    transparent: false,
    opacity: 1,
    depthTest: true,
    depthWrite: true,
    alphaTest: parameters.alphaTest ?? 0,
    alphaToCoverage: false
  })
}

// 作用：按物体类型创建预览材质：Fog 为固定 0.22 不透明度的双面半透明；
//       有 openness（镂空度）或 net 时为双面半透明，不透明度 = max(0.25, 1 - openness)；
//       其余为不透明材质（opaqueMaterial）。半透明材质都不写深度，避免遮挡后方物体。
// Nets take their holes from the texture alpha, so they always blend; an alpha
// cutoff would discard them once mipmaps average the strands below it.
function sceneMaterial(item, parameters = {}, openness = 0, net = false) {
  if (item.type === 'Fog') return new THREE.MeshStandardMaterial({
    ...parameters, color: colorFor(item.type), transparent: true, opacity: 0.22,
    depthTest: true, depthWrite: false, side: THREE.DoubleSide
  })
  if (openness > 0 || net) return new THREE.MeshStandardMaterial({
    ...parameters, transparent: true, opacity: Math.max(0.25, 1 - openness),
    depthTest: true, depthWrite: false, side: THREE.DoubleSide
  })
  return opaqueMaterial(parameters)
}

// 作用：创建水面预览用的 ShaderMaterial（纯视觉效果，不参与辐射/能量平衡计算）。
// 波形参数：
//   - 波长 wavelength = 水体较短边 × 0.18，限制在 1.2–12（场景长度单位，一般为 m）；
//   - 风速取 config.fluid.windSpeed（缺省 2）；风向取 config.fluid.windDirection（度）。
//   - 振幅：材料参数 slopeVariance > 0 时按 sqrt(slopeVariance) × 波长 × 0.12，限幅 0.015–0.28；
//     否则按风速 0.025 + 0.012 × 风速，限幅 0.025–0.22。
// 着色器：顶点着色器叠加 3 个不同方向/频率的正弦波（权重 0.56/0.29/0.15），解析求梯度得到法线；
//   片元着色器用固定方向光做漫反射 + 高光 + 菲涅耳混色，最后做 1/2.2 伽马。uTime 由动画循环更新。
function waterMaterial(item, config) {
  const [sizeX = 1, , sizeZ = 1] = item.dimensions || []
  const waterProperties = (config?.materials || []).find((entry) => entry.name === item.materialName)?.params || {}
  const windSpeed = Math.max(0, Number(config?.fluid?.windSpeed) || 2)
  const windAngle = THREE.MathUtils.degToRad(Number(config?.fluid?.windDirection) || 0)
  const wavelength = THREE.MathUtils.clamp(Math.min(sizeX, sizeZ) * .18, 1.2, 12)
  const slopeVariance = Math.max(0, Number(waterProperties.slopeVariance) || 0)
  const amplitude = slopeVariance > 0
    ? THREE.MathUtils.clamp(Math.sqrt(slopeVariance) * wavelength * .12, .015, .28)
    : THREE.MathUtils.clamp(.025 + windSpeed * .012, .025, .22)
  return new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    toneMapped: false,
    uniforms: {
      uTime: { value: 0 },
      uAmplitude: { value: amplitude },
      uFrequency: { value: Math.PI * 2 / wavelength },
      uSpeed: { value: .65 + Math.min(windSpeed, 15) * .08 },
      uWind: { value: new THREE.Vector2(Math.sin(windAngle), Math.cos(windAngle)) }
    },
    vertexShader: `
      uniform float uTime;
      uniform float uAmplitude;
      uniform float uFrequency;
      uniform float uSpeed;
      uniform vec2 uWind;
      out vec3 vWorldPosition;
      out vec3 vWaveNormal;
      out float vWaveHeight;

      void main() {
        vec2 direction1 = normalize(uWind + vec2(0.0001, 0.0));
        vec2 direction2 = vec2(-direction1.y, direction1.x);
        float phase1 = dot(position.xz, direction1) * uFrequency + uTime * uSpeed;
        float phase2 = dot(position.xz, normalize(direction1 + direction2 * 0.72)) * uFrequency * 1.83 + uTime * uSpeed * 1.31;
        float phase3 = dot(position.xz, normalize(direction1 - direction2 * 1.15)) * uFrequency * 3.10 - uTime * uSpeed * 1.72;
        float wave = sin(phase1) * 0.56 + sin(phase2) * 0.29 + sin(phase3) * 0.15;
        float dh1 = cos(phase1) * uAmplitude * 0.56 * uFrequency;
        float dh2 = cos(phase2) * uAmplitude * 0.29 * uFrequency * 1.83;
        float dh3 = cos(phase3) * uAmplitude * 0.15 * uFrequency * 3.10;
        vec2 d2 = normalize(direction1 + direction2 * 0.72);
        vec2 d3 = normalize(direction1 - direction2 * 1.15);
        vec2 gradient = direction1 * dh1 + d2 * dh2 + d3 * dh3;
        vec3 transformed = position;
        transformed.y += wave * uAmplitude;
        vWaveHeight = wave;
        vWaveNormal = normalize(normalMatrix * vec3(-gradient.x, 1.0, -gradient.y));
        vec4 worldPosition = modelMatrix * vec4(transformed, 1.0);
        vWorldPosition = worldPosition.xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float;
      in vec3 vWorldPosition;
      in vec3 vWaveNormal;
      in float vWaveHeight;
      out vec4 outColor;

      void main() {
        vec3 normal = normalize(gl_FrontFacing ? vWaveNormal : -vWaveNormal);
        vec3 viewDirection = normalize(cameraPosition - vWorldPosition);
        vec3 lightDirection = normalize(vec3(0.38, 0.88, 0.27));
        vec3 halfDirection = normalize(lightDirection + viewDirection);
        float diffuse = max(dot(normal, lightDirection), 0.0);
        float specular = pow(max(dot(normal, halfDirection), 0.0), 96.0);
        float fresnel = pow(1.0 - max(dot(normal, viewDirection), 0.0), 4.0);
        vec3 deepWater = vec3(0.018, 0.20, 0.31);
        vec3 crestWater = vec3(0.10, 0.48, 0.61);
        vec3 color = mix(deepWater, crestWater, clamp(0.42 + vWaveHeight * 0.16 + diffuse * 0.28, 0.0, 1.0));
        color = mix(color, vec3(0.34, 0.67, 0.78), fresnel * 0.42);
        color += vec3(1.0, 0.94, 0.78) * specular * 1.35;
        outColor = vec4(pow(color, vec3(1.0 / 2.2)), 0.86);
      }
    `
  })
}

// 作用：生成位于 XZ 平面（y = 0）的椭圆水面网格，半轴为 sizeX/2、sizeZ/2，中心在原点。
// 结构：中心一个顶点 + radialSegments 圈同心环（每圈 angularSegments 个顶点）；
//       最内圈与中心连成扇形，其余相邻两圈之间用两个三角形填充。
function ellipseWaterGeometry(sizeX, sizeZ, radialSegments, angularSegments) {
  const positions = [0, 0, 0]
  const indices = []
  for (let ring = 1; ring <= radialSegments; ring += 1) {
    const radius = ring / radialSegments
    for (let segment = 0; segment < angularSegments; segment += 1) {
      const angle = segment / angularSegments * Math.PI * 2
      positions.push(Math.cos(angle) * sizeX * .5 * radius, 0, Math.sin(angle) * sizeZ * .5 * radius)
    }
  }
  for (let segment = 0; segment < angularSegments; segment += 1) {
    indices.push(0, 1 + segment, 1 + (segment + 1) % angularSegments)
  }
  for (let ring = 1; ring < radialSegments; ring += 1) {
    const inner = 1 + (ring - 1) * angularSegments
    const outer = inner + angularSegments
    for (let segment = 0; segment < angularSegments; segment += 1) {
      const next = (segment + 1) % angularSegments
      indices.push(inner + segment, outer + segment, outer + next)
      indices.push(inner + segment, outer + next, inner + next)
    }
  }
  const geometry = new THREE.BufferGeometry()
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3))
  geometry.setIndex(indices)
  geometry.computeVertexNormals()
  return geometry
}

// 作用：为“生成式水体”物体创建预览：带波浪着色器的水面，包在 THREE.Group 里。
// 细分：平面按尺寸 × 1.5 取分段数，限制在 16–96；椭球形（shape 含 ellipsoid）改用同心环网格，
//       环数 6–24、每环 48–192 段。平面几何需绕 X 轴旋转 -90° 才能落在 XZ 平面。
// 说明：mesh.userData.waterSurface 标记水面，动画循环据此累加 uTime。
function generatedWaterPreview(item, config) {
  const [sizeX = 1, , sizeZ = 1] = item.dimensions || []
  const segmentsX = Math.max(16, Math.min(96, Math.round(sizeX * 1.5)))
  const segmentsZ = Math.max(16, Math.min(96, Math.round(sizeZ * 1.5)))
  const ellipse = String(item.shape || '').toLowerCase().includes('ellipsoid')
  const geometry = ellipse
    ? ellipseWaterGeometry(
        sizeX,
        sizeZ,
        Math.max(6, Math.min(24, Math.round(Math.min(sizeX, sizeZ) / 2))),
        Math.max(48, Math.min(192, segmentsX + segmentsZ))
      )
    : new THREE.PlaneGeometry(sizeX, sizeZ, segmentsX, segmentsZ)
  if (!ellipse) geometry.rotateX(-Math.PI / 2)
  geometry.computeVertexNormals()
  const mesh = new THREE.Mesh(geometry, waterMaterial(item, config))
  mesh.userData.waterSurface = true
  mesh.renderOrder = 2
  const group = new THREE.Group()
  group.add(mesh)
  return group
}

// 作用：创建火焰的体渲染预览（纯视觉）：单位立方体 [-0.5, 0.5]^3 内做射线步进。
// 参数：seed（generation.parameters.seed 或 medium.seed，缺省 1）；
//       风向/风响应 windResponse（限幅 0–2）使火焰中心随高度向下风向偏移。
// 着色器：相机位置变换到局部坐标求射线；与立方体求交后步进 56 步，起点加抖动以减轻条带；
//   用分形噪声（fbm）扰动火焰半径，半径随高度由 0.36 收窄到 0.035；
//   按“热度”在红 → 橙 → 浅黄之间取色，用 1 - exp(-density × 步长 × 8.5) 做前到后合成，
//   累计不透明度超过 0.985 提前结束。立方体用 BackSide 渲染，相机在体内时也能显示。
// 附带：同一立方体的橙色线框边界（bounds），便于看出体积范围。
function fireVolume(item, config) {
  const parameters = item.generation?.parameters || {}
  const seed = Number(parameters.seed ?? item.medium?.seed ?? 1) || 1
  const windAngle = THREE.MathUtils.degToRad(Number(config?.fluid?.windDirection) || 0)
  const windResponse = THREE.MathUtils.clamp(Number(parameters.windResponse ?? item.medium?.windResponse ?? .35), 0, 2)
  const material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthTest: true,
    depthWrite: false,
    side: THREE.BackSide,
    toneMapped: false,
    uniforms: {
      uTime: { value: seed * .137 },
      uSeed: { value: seed },
      uWind: { value: new THREE.Vector2(Math.sin(windAngle), Math.cos(windAngle)).multiplyScalar(windResponse) }
    },
    vertexShader: `
      out vec3 vLocalPosition;
      flat out vec3 vRayOrigin;
      void main() {
        vLocalPosition = position;
        vRayOrigin = (inverse(modelMatrix) * vec4(cameraPosition, 1.0)).xyz;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      precision highp float;
      in vec3 vLocalPosition;
      flat in vec3 vRayOrigin;
      out vec4 outColor;
      uniform float uTime;
      uniform float uSeed;
      uniform vec2 uWind;

      float hash31(vec3 p) {
        p = fract(p * 0.1031);
        p += dot(p, p.yzx + 33.33 + uSeed * 0.001);
        return fract((p.x + p.y) * p.z);
      }

      float noise3(vec3 p) {
        vec3 cell = floor(p);
        vec3 f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        float n000 = hash31(cell + vec3(0, 0, 0));
        float n100 = hash31(cell + vec3(1, 0, 0));
        float n010 = hash31(cell + vec3(0, 1, 0));
        float n110 = hash31(cell + vec3(1, 1, 0));
        float n001 = hash31(cell + vec3(0, 0, 1));
        float n101 = hash31(cell + vec3(1, 0, 1));
        float n011 = hash31(cell + vec3(0, 1, 1));
        float n111 = hash31(cell + vec3(1, 1, 1));
        return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
                   mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
      }

      float fbm(vec3 p) {
        float value = 0.0;
        float amplitude = 0.55;
        for (int octave = 0; octave < 4; ++octave) {
          value += amplitude * noise3(p);
          p = p * 2.03 + vec3(13.1, 7.7, 5.3);
          amplitude *= 0.48;
        }
        return value;
      }

      vec2 rayBox(vec3 origin, vec3 direction) {
        vec3 safeDirection = vec3(
          abs(direction.x) < 0.00001 ? (direction.x < 0.0 ? -0.00001 : 0.00001) : direction.x,
          abs(direction.y) < 0.00001 ? (direction.y < 0.0 ? -0.00001 : 0.00001) : direction.y,
          abs(direction.z) < 0.00001 ? (direction.z < 0.0 ? -0.00001 : 0.00001) : direction.z
        );
        vec3 nearPlane = (-vec3(0.5) - origin) / safeDirection;
        vec3 farPlane = ( vec3(0.5) - origin) / safeDirection;
        vec3 lower = min(nearPlane, farPlane);
        vec3 upper = max(nearPlane, farPlane);
        return vec2(max(max(lower.x, lower.y), lower.z), min(min(upper.x, upper.y), upper.z));
      }

      void main() {
        vec3 rayOrigin = vRayOrigin;
        vec3 rayDirection = normalize(vLocalPosition - rayOrigin);
        vec2 hit = rayBox(rayOrigin, rayDirection);
        float rayStart = max(hit.x, 0.0);
        if (hit.y <= rayStart) discard;

        const int STEPS = 56;
        float stepLength = (hit.y - rayStart) / float(STEPS);
        float jitter = hash31(vec3(gl_FragCoord.xy, uTime)) * stepLength;
        vec3 accumulatedColor = vec3(0.0);
        float accumulatedAlpha = 0.0;

        for (int sampleIndex = 0; sampleIndex < STEPS; ++sampleIndex) {
          float travel = rayStart + jitter + (float(sampleIndex) + 0.5) * stepLength;
          if (travel > hit.y || accumulatedAlpha > 0.985) break;
          vec3 p = rayOrigin + rayDirection * travel;
          float height = clamp(p.y + 0.5, 0.0, 1.0);
          float rise = uTime * 1.7;
          float coarse = fbm(vec3(p.xz * 3.2, height * 2.7 - rise));
          float fine = noise3(vec3(p.xz * 8.0 + coarse, height * 7.0 - rise * 1.9));
          vec2 flutter = vec2(
            noise3(vec3(height * 3.0, rise * 0.55, uSeed)) - 0.5,
            noise3(vec3(uSeed, height * 3.2, rise * 0.48)) - 0.5
          );
          vec2 center = uWind * height * height * 0.22 + flutter * height * 0.16;
          float radius = mix(0.36, 0.035, pow(height, 0.72));
          float radial = length(p.xz - center) / max(radius, 0.01);
          float distortedEdge = 0.88 + (coarse - 0.5) * 0.52 + (fine - 0.5) * 0.20;
          float body = 1.0 - smoothstep(distortedEdge, distortedEdge + 0.28, radial);
          float vertical = smoothstep(0.0, 0.055, height) * (1.0 - smoothstep(0.88, 1.0, height));
          float tongues = smoothstep(0.28, 0.72, coarse + body * 0.30);
          float density = body * vertical * mix(0.42, 1.0, tongues);
          if (density < 0.004) continue;

          float core = (1.0 - smoothstep(0.0, 0.72, radial)) * (1.0 - height * 0.58);
          float heat = clamp(core + density * 0.48, 0.0, 1.0);
          vec3 edgeColor = vec3(1.0, 0.075, 0.004);
          vec3 middleColor = vec3(1.0, 0.48, 0.015);
          vec3 coreColor = vec3(1.0, 0.92, 0.48);
          vec3 flameColor = mix(edgeColor, middleColor, smoothstep(0.08, 0.52, heat));
          flameColor = mix(flameColor, coreColor, smoothstep(0.58, 0.94, heat));
          float sampleAlpha = 1.0 - exp(-density * stepLength * 8.5);
          accumulatedColor += (1.0 - accumulatedAlpha) * flameColor * sampleAlpha;
          accumulatedAlpha += (1.0 - accumulatedAlpha) * sampleAlpha;
        }

        if (accumulatedAlpha < 0.008) discard;
        outColor = vec4(accumulatedColor / max(accumulatedAlpha, 0.001), accumulatedAlpha * 0.92);
      }
    `
  })

  const group = new THREE.Group()
  // 步骤：组装火焰体积网格（renderOrder 4）与边界线框（renderOrder 3），返回 Group
  const volume = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), material)
  volume.renderOrder = 4
  volume.frustumCulled = true
  volume.userData.fireVolume = true
  group.add(volume)

  const boundsSource = new THREE.BoxGeometry(1, 1, 1)
  const boundsGeometry = new THREE.EdgesGeometry(boundsSource)
  boundsSource.dispose()
  const bounds = new THREE.LineSegments(
    boundsGeometry,
    new THREE.LineBasicMaterial({ color: 0xff8b32, transparent: true, opacity: .14, depthWrite: false })
  )
  bounds.renderOrder = 3
  group.add(bounds)
  return group
}

// 作用：为没有 OBJ 网格的物体（植被/建筑等基本体、Fire、Fog）创建单位尺寸的几何体并按 dimensions 缩放。
// 形状：shape 含 ellipsoid 用球体，否则用长方体；Fire 用火焰体渲染（fireVolume），Fog 用半透明体。
// 坐标：普通物体的 dimensions 已是 Three.js 顺序（X、Y 向上、Z）；
//       Fire/Fog 若 medium.coordinateOrder 为 'XYZ'（Z 向上的工程顺序），则交换第 2、3 个尺寸。
function primitive(item, config) {
  const [sizeX = 1, sizeY = 1, sizeZ = 1] = item.dimensions
  if (item.type === 'Fire') {
    const group = fireVolume(item, config)
    const standardAxes = item.medium?.coordinateOrder === 'XYZ'
    group.scale.set(sizeX, standardAxes ? sizeZ : sizeY, standardAxes ? sizeY : sizeZ)
    return group
  }
  if (item.type === 'Fog') {
    const geometry = item.shape.toLowerCase().includes('ellipsoid')
      ? new THREE.SphereGeometry(.5, 24, 14)
      : new THREE.BoxGeometry(1, 1, 1)
    const mesh = new THREE.Mesh(geometry, sceneMaterial(item, { color: colorFor(item.type), roughness: 1 }))
    const standardAxes = item.medium?.coordinateOrder === 'XYZ'
    mesh.scale.set(sizeX, standardAxes ? sizeZ : sizeY, standardAxes ? sizeY : sizeZ)
    mesh.renderOrder = 3
    return mesh
  }
  const geometry = item.shape.toLowerCase().includes('ellipsoid')
    ? new THREE.SphereGeometry(.5, 16, 10)
    : new THREE.BoxGeometry(1, 1, 1)
  const mesh = new THREE.Mesh(geometry, sceneMaterial(item, { color: colorFor(item.type), roughness: .82 }))
  // Project dimensions already use Three.js order: X, Y-up, Z.
  mesh.scale.set(sizeX, sizeY, sizeZ)
  return mesh
}

// 作用：对“贴地”物体（isGroundedObject）按其底面轮廓在 DEM 上的高度重新计算放置高度 z；
//       非贴地物体原样返回。north/east 对应位置文件的 x/y（场景坐标，单位 m）。
function groundedPreviewPlacement(item, placement, footprint, config) {
  if (!isGroundedObject(item)) return placement
  const z = groundedPlacementHeight(footprint,
    { north: placement.x, east: placement.y, scale: placement.scale, rotation: placement.rotation },
    (north, east) => sceneTerrainHeight(config, north, east))
  return { ...placement, z }
}

// 地面、对象和编辑共用预览 DEM，缺测样本回到最低高程。
export function createDemHeightSampler(dem) {
  const width = Math.max(2, Math.round(Number(dem?.terrainWidth) || 0))
  const height = Math.max(2, Math.round(Number(dem?.terrainHeight) || 0))
  const values = Array.isArray(dem?.terrainValues) ? dem.terrainValues : []
  if (values.length !== width * height) return null
  const fallback = Number.isFinite(Number(dem.minimum)) ? Number(dem.minimum) : 0
  // 按行主序读取预览格点；缺测或非有限值使用地形最低高程或零。
  const sample = (column, row) => {
    const raw = values[row * width + column]
    const value = raw == null ? Number.NaN : Number(raw)
    return Number.isFinite(value) ? value : fallback
  }
  return (eastFraction, southFraction) => {
    const u = THREE.MathUtils.clamp(eastFraction, 0, 1) * (width - 1)
    const v = THREE.MathUtils.clamp(southFraction, 0, 1) * (height - 1)
    const x0 = Math.floor(u), y0 = Math.floor(v)
    const x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1)
    const top = THREE.MathUtils.lerp(sample(x0, y0), sample(x1, y0), u - x0)
    const bottom = THREE.MathUtils.lerp(sample(x0, y1), sample(x1, y1), u - x0)
    return Math.max(0, THREE.MathUtils.lerp(top, bottom, v - y0) - fallback)
  }
}

// north/east 是相对场景西南角的米制坐标，DEM 第 0 行在北边。
export function sceneTerrainHeight(config, north, east) {
  if (!config?.scene?.terrain) return 0
  const surface = createDemHeightSampler(config.scene.demInfo)
  return surface ? surface(Number(east) / Math.max(0.1, Number(config.scene.y)), 1 - Number(north) / Math.max(0.1, Number(config.scene.x))) : 0
}

// 作用：每个运动体独立的线性同余随机数（a = 1664525, c = 1013904223, 模 2^32），返回 [0,1)。
//       种子由 movement.seed 与实例序号混合而来，因此预览中的随机游走可重复。
function nextMovementRandom(movement) {
  movement.randomState = (Math.imul(movement.randomState, 1664525) + 1013904223) >>> 0
  return movement.randomState / 4294967296
}

// 作用：随机选一个新的水平行进方向，并重新抽取速度（均值 speed ± speedVariation）
//       与下一次转向的剩余时间（turnInterval 的 0.5–1.5 倍）。
function chooseMovementDirection(movement) {
  const angle = nextMovementRandom(movement) * Math.PI * 2
  movement.directionX = Math.cos(angle)
  movement.directionZ = Math.sin(angle)
  movement.currentSpeed = Math.max(0, movement.speed + (nextMovementRandom(movement) * 2 - 1) * movement.speedVariation)
  movement.turnRemaining = movement.turnInterval * (.5 + nextMovementRandom(movement))
}

// 作用：仅对启用了 movement 的 Human/Vehicle/Ship 在预览中挂随机游走状态（userData.randomMovement）。
// 参数：range 为相对出生点的最大游走半径（场景单位 × sceneScale）；min/max 为世界边界；
//       heightOffset 记录物体相对地形的初始抬升，地形上起伏时保持不变。
// 说明：这只是编辑器预览动画；引擎（histream）不读取 movement 字段，计算时物体仍按位置文件中的静态位置处理，
//   用户手册 8.5 节也说明随机移动不是交通流求解器。movement 的 range 为相对出生点的游走半径（m），
//   turnInterval 为转向间隔（s）。
function attachRandomMovement(object, item, placementIndex, config, sceneScale, worldWidth, worldDepth) {
  if ((item.type !== 'Human' && item.type !== 'Vehicle' && item.type !== 'Ship') || !item.movement?.enabled) return
  const movement = {
    enabled: true,
    speed: Math.max(0, Number(item.movement.speed) || 0),
    speedVariation: Math.max(0, Number(item.movement.speedVariation) || 0),
    range: Math.max(.1, Number(item.movement.range) || .1) * sceneScale,
    turnInterval: Math.max(.1, Number(item.movement.turnInterval) || .1),
    randomState: ((Math.round(Number(item.movement.seed) || 1) + Math.imul(placementIndex + 1, 2654435761)) >>> 0),
    originX: object.position.x,
    originZ: object.position.z,
    minX: -worldWidth / 2,
    maxX: worldWidth / 2,
    minZ: -worldDepth / 2,
    maxZ: worldDepth / 2,
    heightOffset: object.position.y - sceneTerrainHeight(config, (object.position.x + worldWidth / 2) / sceneScale, (object.position.z + worldDepth / 2) / sceneScale) * sceneScale,
    sceneScale
  }
  chooseMovementDirection(movement)
  object.userData.randomMovement = movement
}

// 作用：每帧推进预览动态：火焰体积/水面着色器的 uTime，以及随机游走物体的位置与朝向。
// 输入：deltaSeconds 为帧间隔，限幅到 [0, 0.1] s，避免切后台后一步跳太远。
// 步骤：1) 累加着色器时间（共享材质的水面每帧只累加一次）；
//       2) 到转向时间则换方向；3) 沿当前方向前进；超出游走半径时朝出生点调头（±30° 抖动）；
//       4) 触到世界边界反向并限位；5) 朝向跟随运动方向；
//       6) 高度 = 地形高度 + 贴地抬升（贴地物体按底面轮廓重算，否则沿用初始抬升）。
export function updateSceneDynamics(world, deltaSeconds, config) {
  const elapsed = Math.min(.1, Math.max(0, Number(deltaSeconds) || 0))
  if (!elapsed || !config?.scene) return
  const sceneScale = Math.min(1, 45 / Math.max(config.scene.x, config.scene.y, 1))
  const worldWidth = config.scene.x * sceneScale
  const worldDepth = config.scene.y * sceneScale
  const animatedWaterMaterials = new Set()
  world.traverse((object) => {
    if (object.userData.fireVolume && object.material?.uniforms?.uTime) {
      object.material.uniforms.uTime.value += elapsed
    }
    if (object.userData.waterSurface && object.material?.uniforms?.uTime && !animatedWaterMaterials.has(object.material)) {
      object.material.uniforms.uTime.value += elapsed
      animatedWaterMaterials.add(object.material)
    }
    const movement = object.userData.randomMovement
    if (!movement?.enabled) return
    movement.turnRemaining -= elapsed
    if (movement.turnRemaining <= 0) chooseMovementDirection(movement)

    const distance = movement.currentSpeed * movement.sceneScale * elapsed
    let nextX = object.position.x + movement.directionX * distance
    let nextZ = object.position.z + movement.directionZ * distance
    const offsetX = nextX - movement.originX
    const offsetZ = nextZ - movement.originZ
    if (offsetX * offsetX + offsetZ * offsetZ > movement.range * movement.range) {
      const inwardAngle = Math.atan2(movement.originX - object.position.x, movement.originZ - object.position.z)
      const jitter = (nextMovementRandom(movement) - .5) * Math.PI / 3
      movement.directionX = Math.sin(inwardAngle + jitter)
      movement.directionZ = Math.cos(inwardAngle + jitter)
      nextX = object.position.x + movement.directionX * distance
      nextZ = object.position.z + movement.directionZ * distance
    }
    if (nextX < movement.minX || nextX > movement.maxX) movement.directionX *= -1
    if (nextZ < movement.minZ || nextZ > movement.maxZ) movement.directionZ *= -1
    object.position.x = THREE.MathUtils.clamp(object.position.x + movement.directionX * distance, movement.minX, movement.maxX)
    object.position.z = THREE.MathUtils.clamp(object.position.z + movement.directionZ * distance, movement.minZ, movement.maxZ)
    object.rotation.y = -Math.atan2(movement.directionZ, movement.directionX)
    const sceneX = (object.position.x + worldWidth / 2) / sceneScale
    const sceneY = (object.position.z + worldDepth / 2) / sceneScale
    const footprint = object.userData.projectGroundFootprint
    const lift = footprint
      ? groundedPlacementHeight(footprint, { north: sceneX, east: sceneY, scale: object.scale.x / sceneScale, rotation: -THREE.MathUtils.radToDeg(object.rotation.y) },
        (north, east) => sceneTerrainHeight(config, north, east)) * sceneScale
      : movement.heightOffset
    object.position.y = sceneTerrainHeight(config, sceneX, sceneY) * sceneScale + lift
  })
}

// 作用：把 project.json 中的对象列表加载为 Three.js 预览场景，返回实际创建的实例数；
//       若加载过程中被更新的一次加载取代（isCurrent() 为 false）则返回 null。
// 输入：api.readText 读位置文件与 OBJ；config.scene（x/y 为场景尺寸 m，offsetX/Y/Z 为原点偏移）。
// 坐标约定：位置文件 x = 北向、y = 东向、z = 高度（m）；Three.js 世界中 X ← x、Z ← y、Y ← z；
//       世界整体按 sceneScale = min(1, 45 / max(x, y)) 缩放并以场景中心为原点；
//       rotation 为度，绕 Y 轴取负号旋转。
// 步骤：1) 清掉上次加载的物体；2) 逐对象读取位置并抽样；
//       3) 有 OBJ 文件的物体：解析（按文件缓存）、克隆、落地、设置材质，再按位置实例化；
//       4) 无 OBJ 或属于参与介质（Fire/Fog/medium）的物体：用 primitive 基本体按位置实例化；
//       5) 单个对象失败只记日志，不中断其余对象；6) 输出汇总日志。
// isCurrent() turns false when a newer load has started; that load owns the scene.
export async function loadXmlScene({ api, world, config, log, isCurrent = () => true }) {
  for (const child of [...world.children]) {
    if (child.userData.projectObject || child.userData.kind === 'vegetation' || child.userData.kind === 'building') {
      world.remove(child)
      dispose(child)
    }
  }

  // 步骤 2 准备：取对象列表，计算世界缩放 sceneScale 与场景原点偏移（offsetX/Y/Z）
  const items = config.objects.items || []
  const sceneScale = Math.min(1, 45 / Math.max(config.scene.x, config.scene.y, 1))
  const worldWidth = config.scene.x * sceneScale
  const worldDepth = config.scene.y * sceneScale
  const offsetX = Number(config.scene.offsetX) || 0
  const offsetY = Number(config.scene.offsetY) || 0
  const offsetZ = Number(config.scene.offsetZ) || 0
  let instanceCount = 0
  let sourceInstanceCount = 0
  let previewTextureMeshCount = 0
  const objSourceCache = new Map()

  for (const [itemIndex, item] of items.entries()) {
    try {
      let placements = [{ x: config.scene.x / 2, y: config.scene.y / 2, z: 0, scale: 1, rotation: 0 }]
      if (item.positionFile) {
        const result = await api.readText(item.positionFile)
        if (!isCurrent()) return null
        // 读取位置文件（未配置 positionFile 的对象放在场景中心、高度 0）
        placements = positionsFromText(result.content)
        sourceInstanceCount += placements.length
        // Preview the complete source scene. Offsets only move the calculation
        // domain origin; clipping is applied to the temporary runtime project.
        placements = placements.map((placement) => ({
          ...placement,
          x: placement.x - offsetX,
          y: placement.y - offsetZ,
          z: placement.z - offsetY
        }))
      } else {
        sourceInstanceCount += placements.length
      }
      placements = samplePlacements(placements)

      // 步骤 3：参与介质（Fire/Fog/medium）不使用 OBJ，直接走下面的基本体分支
      const participatingMedium = item.type === 'Fire' || item.type === 'Fog' || Boolean(item.medium)
      if (item.fileName && !participatingMedium) {
        let source
        if (item.type === 'Water' && item.sourceKind === 'prim') source = generatedWaterPreview(item, config)
        else {
          let cached = objSourceCache.get(item.fileName)
          if (!cached) {
            const result = await api.readText(item.fileName)
            if (!isCurrent()) return null
            cached = new OBJLoader().parse(result.content)
            objSourceCache.set(item.fileName, cached)
          }
          source = cached.clone(true)
          source.traverse((child) => { if (child.geometry) child.geometry = child.geometry.clone() })
        }
        // 把源模型抬到底面 y = 0，便于按 placement.z 与地形高度落地
        const sourceBounds = new THREE.Box3().setFromObject(source)
        if (Number.isFinite(sourceBounds.min.y)) source.position.y -= sourceBounds.min.y
        source.traverse((child) => {
          if (!child.isMesh) return
          child.castShadow = item.type !== 'Water'
          child.receiveShadow = true
          // Imported GIS/City OBJ files frequently contain clockwise roof
          // rings. Render both sides in the editor so valid faces are not
          // hidden solely because their winding is reversed.
          if (item.type === 'Water') {
            if (!child.userData.waterSurface) child.material = waterMaterial(item, config)
            child.userData.waterSurface = true
            child.renderOrder = 2
          } else {
            // 非水体网格：按光谱配置选择类别纹理（优先）/程序化预览纹理/顶点色，并确定镂空度 openness；
            // 镂空度取 opennessTexture 的 (min + max) / 2，否则取 spectrum.openness（仅用于预览透明度）。
            const hasVertexColors = child.geometry?.hasAttribute('color')
            const spectrum = previewSpectrum(item, child, config)
            const preview = spectrum?.previewTexture
            const classTexture = spectrum?.classTexture?.enabled && spectrum.classTexture.fileName ? spectrum.classTexture : null
            const imageMap = classTexture ? loadImageTexture(classTexture.fileName) : null
            const previewEnabled = !imageMap && Boolean(preview?.enabled)
            if (imageMap || previewEnabled) {
              child.geometry = applyProjectedUvs(child.geometry, imageMap ? classTexture.repeatSize : preview.repeatSize)
              previewTextureMeshCount += 1
            }
            const opennessTexture = spectrum?.opennessTexture?.enabled ? spectrum.opennessTexture : null
            const openness = opennessTexture
              ? (Number(opennessTexture.minOpenness) + Number(opennessTexture.maxOpenness)) / 2
              : Math.max(0, Number(spectrum?.openness) || 0)
            const net = previewEnabled && preview.preset === 'shade-net'
            child.material = sceneMaterial(item, {
              // Realistic library OBJ files embed per-vertex material colors so
              // bark, leaves, glass, tyres and sails remain visually distinct
              // without requiring sidecar texture loading in the editor.
              color: imageMap || previewEnabled || hasVertexColors ? 0xffffff : colorFor(item.type),
              vertexColors: imageMap || previewEnabled ? false : hasVertexColors,
              map: imageMap || (previewEnabled ? createPreviewTexture(String(preview.preset || 'concrete')) : null),
              roughness: .78,
              side: THREE.DoubleSide
            }, openness, net)
          }
        })
        // 贴地用的底面轮廓：优先用工程给出的 groundFootprint，否则取源模型包围盒在 XZ 面的范围
        const groundFootprint = item.groundFootprint || { minX: sourceBounds.min.x, maxX: sourceBounds.max.x, minZ: sourceBounds.min.z, maxZ: sourceBounds.max.z }
        for (const [placementIndex, sourcePlacement] of placements.entries()) {
          const placement = groundedPreviewPlacement(item, sourcePlacement, groundFootprint, config)
          const object = source.clone(true)
          object.userData.projectObject = true
          object.userData.projectGroundFootprint = isGroundedObject(item) ? groundFootprint : null
          object.scale.setScalar(sceneScale * placement.scale)
          const groundHeight = sceneTerrainHeight(config, placement.x, placement.y)
          object.position.set(placement.x * sceneScale - worldWidth / 2, (placement.z + groundHeight) * sceneScale, placement.y * sceneScale - worldDepth / 2)
          object.rotation.y = -THREE.MathUtils.degToRad(placement.rotation)
          object.userData.projectObjectIndex = itemIndex
          object.userData.projectPlacementIndex = placement.sourceIndex ?? placementIndex
          object.userData.projectPlacement = { ...placement }
          object.userData.projectInitialScale = object.scale.clone()
          object.userData.projectVerticalAnchor = 0
          attachRandomMovement(object, item, placementIndex, config, sceneScale, worldWidth, worldDepth)
          world.add(object)
          instanceCount += 1
        }
      } else {
        // 步骤 4：基本体分支；放置时抬高 scale.y / 2，使以中心为原点的基本体底面落在地面上
        const dimensions = Array.isArray(item.dimensions) ? item.dimensions.map(Number) : [1, 1, 1]
        const groundFootprint = item.groundFootprint || { minX: -dimensions[0] / 2, maxX: dimensions[0] / 2, minZ: -dimensions[2] / 2, maxZ: dimensions[2] / 2 }
        for (const [placementIndex, sourcePlacement] of placements.entries()) {
          const placement = groundedPreviewPlacement(item, sourcePlacement, groundFootprint, config)
          const object = primitive(item, config)
          object.userData.projectObject = true
          object.userData.projectGroundFootprint = isGroundedObject(item) ? groundFootprint : null
          object.userData.kind = String(item.type).toLowerCase().includes('build') ? 'building' : 'vegetation'
          object.scale.multiplyScalar(sceneScale * placement.scale)
          const groundHeight = sceneTerrainHeight(config, placement.x, placement.y)
          object.position.set(placement.x * sceneScale - worldWidth / 2, (placement.z + groundHeight) * sceneScale + object.scale.y / 2, placement.y * sceneScale - worldDepth / 2)
          object.rotation.y = -THREE.MathUtils.degToRad(placement.rotation)
          object.userData.projectObjectIndex = itemIndex
          object.userData.projectPlacementIndex = placement.sourceIndex ?? placementIndex
          object.userData.projectPlacement = { ...placement }
          object.userData.projectInitialScale = object.scale.clone()
          object.userData.projectVerticalAnchor = object.scale.y / 2
          attachRandomMovement(object, item, placementIndex, config, sceneScale, worldWidth, worldDepth)
          object.castShadow = object.receiveShadow = true
          world.add(object)
          instanceCount += 1
        }
      }
    } catch (error) {
      if (!isCurrent()) return null
      log(`预览对象 ${item.name} 失败：${error.message}`, 'error')
    }
  }
  // 步骤 6：汇总日志；实例数被 PREVIEW_INSTANCE_LIMIT 抽样时同时显示实际总数
  const sampleLabel = instanceCount < sourceInstanceCount
    ? `，从 ${sourceInstanceCount} 个实际实例中抽样预览 ${instanceCount} 个`
    : `、${instanceCount} 个场景对象`
  const textureLabel = previewTextureMeshCount ? `，${previewTextureMeshCount} 个 Mesh 使用预览纹理` : ''
  log(`Three.js 已按 project.json 加载 ${items.length} 类${sampleLabel}${textureLabel}`, 'success')
  return instanceCount
}
