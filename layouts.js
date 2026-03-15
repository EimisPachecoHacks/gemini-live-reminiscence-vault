/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Layout functions — ported from backend/server.py to run client-side.
 * Each function takes the images array and returns { [imageId]: [x, y, z] }
 * with coordinates in the 0-1 range.
 */

const { PI, sin, cos, acos, sqrt, ceil, round, abs, min, max } = Math

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Sort images chronologically by metadata.date (missing → "9999"). */
function sortByDate(images) {
  return [...images]
    .map(img => ({
      id: img.id,
      date: img.metadata?.date || '9999'
    }))
    .sort((a, b) => (a.date < b.date ? -1 : a.date > b.date ? 1 : 0))
    .map(p => p.id)
}

/** Group images by country (last comma-separated component of location). */
function groupByCountry(images) {
  const groups = {}
  for (const img of images) {
    const loc = img.metadata?.location || ''
    const country = loc ? loc.split(',').pop().trim() : ''
    if (!groups[country]) groups[country] = []
    groups[country].push(img.id)
  }
  // Largest groups first
  return Object.entries(groups).sort((a, b) => b[1].length - a[1].length)
}

function r4(v) { return Math.round(v * 10000) / 10000 }

// ---------------------------------------------------------------------------
// Layout functions
// ---------------------------------------------------------------------------

export function fibonacciSphere(images) {
  const n = images.length
  const sortedGroups = groupByCountry(images)
  const positions = {}
  const goldenRatio = (1 + sqrt(5)) / 2
  let globalIdx = 0

  for (const [, ids] of sortedGroups) {
    for (let local = 0; local < ids.length; local++) {
      const i = globalIdx + local
      const theta = acos(1 - 2 * (i + 0.5) / n)
      const phi = 2 * PI * i / goldenRatio
      positions[ids[local]] = [
        r4(0.5 + 0.5 * sin(theta) * cos(phi)),
        r4(0.5 + 0.5 * sin(theta) * sin(phi)),
        r4(0.5 + 0.5 * cos(theta))
      ]
    }
    globalIdx += ids.length
  }
  return positions
}

export function gridLayout(images) {
  const n = images.length
  const cols = 10
  const rows = ceil(n / cols)
  const positions = {}
  for (let idx = 0; idx < n; idx++) {
    const row = Math.floor(idx / cols)
    const col = idx % cols
    positions[images[idx].id] = [
      r4((col + 0.5) / cols),
      r4(1.0 - (row + 0.5) / rows),
      0.5
    ]
  }
  return positions
}

export function reelLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const imagesPerRev = 25
  const revolutions = n / imagesPerRev
  const thetaMax = revolutions * 2 * PI
  const radius = 0.20
  const zNear = 0.85
  const zFar = 0.15

  for (let idx = 0; idx < sortedIds.length; idx++) {
    const t = idx / max(n - 1, 1)
    const theta = t * thetaMax
    positions[sortedIds[idx]] = [
      r4(0.5 + radius * cos(theta)),
      r4(0.5 + radius * sin(theta)),
      r4(zNear - t * (zNear - zFar))
    ]
  }
  return positions
}

export function vortexLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const imageSpacing = 0.027
  const armGap = imageSpacing * 1.05
  const b = armGap / (2 * PI)
  const a = 0.005
  const maxRadius = 0.45

  let theta = 0
  for (let idx = 0; idx < sortedIds.length; idx++) {
    let r = a + b * theta
    if (r > maxRadius) r = maxRadius

    const x = 0.5 + r * cos(theta)
    const y = 0.5 + r * sin(theta)
    const tNorm = r / maxRadius
    const z = 0.5 + 0.03 * (1 - tNorm * tNorm)

    positions[sortedIds[idx]] = [r4(x), r4(y), r4(z)]

    if (r < imageSpacing) {
      theta += 2.399963 // golden angle
    } else {
      theta += imageSpacing / r
    }
  }
  return positions
}

export function filmstripLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const numCurves = 4
  const xAmplitude = 0.35
  const zAmplitude = 0.12
  const yTop = 0.92
  const yBottom = 0.08

  for (let idx = 0; idx < sortedIds.length; idx++) {
    const t = idx / max(n - 1, 1)
    const y = yTop - t * (yTop - yBottom)
    const x = 0.5 + xAmplitude * sin(numCurves * 2 * PI * t)
    const z = 0.5 + zAmplitude * cos(numCurves * PI * t)
    positions[sortedIds[idx]] = [r4(x), r4(y), r4(z)]
  }
  return positions
}

export function helixLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const revolutions = 6
  const radius = 0.25
  const yTop = 0.92
  const yBottom = 0.08

  for (let idx = 0; idx < sortedIds.length; idx++) {
    const t = idx / max(n - 1, 1)
    const theta = t * revolutions * 2 * PI
    positions[sortedIds[idx]] = [
      r4(0.5 + radius * cos(theta)),
      r4(yTop - t * (yTop - yBottom)),
      r4(0.5 + radius * sin(theta))
    ]
  }
  return positions
}

export function cascadeLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const cols = 5
  const stripSpacing = 0.025
  const numRows = ceil(n / cols)
  const revolutions = 2.5
  const rx = 0.28
  const rz = 0.20
  const yTop = 0.92
  const yBottom = 0.08

  let idx = 0
  for (let row = 0; row < numRows; row++) {
    if (idx >= n) break
    const t = row / max(numRows - 1, 1)
    const theta = t * revolutions * 2 * PI
    const spineX = 0.5 + rx * sin(theta)
    const spineZ = 0.5 + rz * cos(theta)
    const spineY = yTop - t * (yTop - yBottom)

    // Tangent direction
    let tx = rx * revolutions * 2 * PI * cos(theta)
    let tz = -rz * revolutions * 2 * PI * sin(theta)
    const tLen = sqrt(tx * tx + tz * tz)
    if (tLen > 0) { tx /= tLen; tz /= tLen }

    // Perpendicular in XZ plane
    const perpX = -tz
    const perpZ = tx

    const countInRow = min(cols, n - idx)
    for (let c = 0; c < countInRow; c++) {
      const offset = (c - (cols - 1) / 2) * stripSpacing
      let x = spineX + offset * perpX
      let z = spineZ + offset * perpZ
      let y = spineY

      x = max(0.02, min(0.98, x))
      y = max(0.02, min(0.98, y))
      z = max(0.02, min(0.98, z))

      positions[sortedIds[idx]] = [r4(x), r4(y), r4(z)]
      idx++
    }
  }
  return positions
}

export function waveLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const stripWidth = 2
  const laneSpacingY = 0.04
  const laneSpacingX = 0.012
  const numSteps = ceil(n / stripWidth)
  const curves = 2.6

  let idx = 0
  for (let step = 0; step < numSteps; step++) {
    const t = step / max(numSteps - 1, 1)
    const centerX = 0.50 + 0.33 * sin(2 * PI * curves * t + 0.28) * (1 - 0.28 * t)
    const centerZ = 0.90 - 0.78 * t
    const centerY = 0.22 + 0.12 * t + 0.018 * cos(2 * PI * curves * t)

    const countInStep = min(stripWidth, n - idx)
    for (let lane = 0; lane < countInStep; lane++) {
      const side = lane - (stripWidth - 1) / 2
      let x = centerX + side * laneSpacingX
      let y = centerY + side * laneSpacingY
      let z = centerZ + 0.006 * side * sin(2 * PI * curves * t)

      x = max(0.02, min(0.98, x))
      y = max(0.02, min(0.98, y))
      z = max(0.02, min(0.98, z))

      positions[sortedIds[idx]] = [r4(x), r4(y), r4(z)]
      idx++
    }
  }
  return positions
}

export function ribbonLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const rowsThick = 2
  const rowSpacing = 0.035
  const numPasses = 10
  const yTop = 0.92
  const yBottom = 0.08
  const xLeft = 0.05
  const xRight = 0.95
  const zAmplitude = 0.06

  const imagesPerPass = ceil(n / numPasses)
  const colsPerPass = ceil(imagesPerPass / rowsThick)

  let idx = 0
  for (let p = 0; p < numPasses; p++) {
    const centerY = yTop - (p / max(numPasses - 1, 1)) * (yTop - yBottom)

    for (let col = 0; col < colsPerPass; col++) {
      if (idx >= n) break
      const colT = col / max(colsPerPass - 1, 1)

      // Serpentine X
      const x = p % 2 === 0
        ? xLeft + colT * (xRight - xLeft)
        : xRight - colT * (xRight - xLeft)

      // Gentle sine curve
      const passHeight = (yTop - yBottom) / numPasses
      const curveY = passHeight * 0.4 * sin(colT * 2 * PI)

      // Depth wave
      const overallT = idx / max(n - 1, 1)
      const z = 0.5 + zAmplitude * sin(overallT * numPasses * PI)

      const countInCol = min(rowsThick, n - idx)
      for (let r = 0; r < countInCol; r++) {
        const offset = (r - (rowsThick - 1) / 2) * rowSpacing
        const y = centerY + curveY + offset
        positions[sortedIds[idx]] = [r4(x), r4(y), r4(z)]
        idx++
      }
    }
    if (idx >= n) break
  }
  return positions
}

export function ellipseLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const imagesPerRing = 16
  const ringRadius = 0.22
  const zNear = 0.92
  const zFar = 0.08
  const numRings = ceil(n / imagesPerRing)
  const ringOffsetAngle = 0.45

  let idx = 0
  for (let ring = 0; ring < numRings; ring++) {
    const t = ring / max(numRings - 1, 1)
    const z = zNear - t * (zNear - zFar)
    const countInRing = min(imagesPerRing, n - idx)

    for (let i = 0; i < countInRing; i++) {
      const theta = (2 * PI * i / imagesPerRing) + ring * ringOffsetAngle
      positions[sortedIds[idx]] = [
        r4(0.5 + ringRadius * cos(theta)),
        r4(0.5 + ringRadius * sin(theta)),
        r4(z)
      ]
      idx++
    }
  }
  return positions
}

export function tunnelLayout(images) {
  const n = images.length
  const sortedIds = sortByDate(images)
  const positions = {}
  const imagesPerRing = 100
  const ringRadius = 0.22
  const ringRadiusMin = 0.02       // radius of deepest ring (fills center)
  const zNear = 0.92
  const zFar = 0.50
  const numRings = ceil(n / imagesPerRing)
  const ringOffsetAngle = 0.45

  let idx = 0
  for (let ring = 0; ring < numRings; ring++) {
    const t = ring / max(numRings - 1, 1)
    const z = zNear - t * (zNear - zFar)
    // Radius shrinks with depth — front rings wide, back rings fill center
    const r = ringRadius - t * (ringRadius - ringRadiusMin)
    const countInRing = min(imagesPerRing, n - idx)

    for (let i = 0; i < countInRing; i++) {
      const theta = (2 * PI * i / imagesPerRing) + ring * ringOffsetAngle
      positions[sortedIds[idx]] = [
        r4(0.5 + r * cos(theta)),
        r4(0.5 + r * sin(theta)),
        r4(z)
      ]
      idx++
    }
  }
  return positions
}

// ---------------------------------------------------------------------------
// Layout registry — maps layout name to function
// ---------------------------------------------------------------------------

export const layoutFunctions = {
  sphere: fibonacciSphere,
  grid: gridLayout,
  reel: reelLayout,
  vortex: vortexLayout,
  filmstrip: filmstripLayout,
  helix: helixLayout,
  cascade: cascadeLayout,
  wave: waveLayout,
  ribbon: ribbonLayout,
  ellipse: ellipseLayout,
  tunnel: tunnelLayout,
}

/** Compute a single layout by name. Returns { [imageId]: [x, y, z] }. */
export function computeLayout(name, images) {
  const fn = layoutFunctions[name]
  if (!fn) {
    console.warn(`Unknown layout: ${name}`)
    return Object.fromEntries(images.map(img => [img.id, [0.5, 0.5, 0.5]]))
  }
  return fn(images)
}
