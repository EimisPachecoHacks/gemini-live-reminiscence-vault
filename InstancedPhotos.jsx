/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * InstancedPhotos — Renders up to 1024 photos as a single InstancedMesh.
 *
 * Uses a texture atlas + custom ShaderMaterial for single-draw-call rendering
 * with per-instance UV offsets, billboarding, and opacity control.
 */
import { useRef, useMemo, useEffect } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import useStore from './store'
import { setTargetImage } from './actions'

import vertexShader from './shaders/photoInstanced.vert.glsl?raw'
import fragmentShader from './shaders/photoInstanced.frag.glsl?raw'

const MAX_INSTANCES = 1024
const POSITION_SCALE = 600
const LERP_FACTOR = 0.05
const OPACITY_LERP = 0.1

export default function InstancedPhotos() {
  const meshRef = useRef()

  const images = useStore.use.images()
  const nodePositions = useStore.use.nodePositions()
  const highlightNodes = useStore.use.highlightNodes()
  const targetImage = useStore.use.targetImage()
  const xRayMode = useStore.use.xRayMode()
  const atlasManifest = useStore.use.atlasManifest()
  const atlasImageMap = useStore.use.atlasImageMap()

  const count = images?.length || 0

  // Load atlas texture
  const atlasTexture = useMemo(() => {
    if (!atlasManifest?.atlases?.[0]) return null
    const loader = new THREE.TextureLoader()
    const url = `/atlas/${atlasManifest.atlases[0].file}`
    const tex = loader.load(url)
    tex.minFilter = THREE.LinearFilter
    tex.magFilter = THREE.LinearFilter
    tex.flipY = false // Atlas is top-left origin
    tex.colorSpace = THREE.NoColorSpace
    return tex
  }, [atlasManifest])

  // Geometry: 16x16 quad (matches visual size for raycasting to work)
  const geometry = useMemo(() => new THREE.PlaneGeometry(16, 16), [])

  // ShaderMaterial
  const material = useMemo(() => {
    const grid = atlasManifest?.atlasGrid || 32
    return new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        atlasTexture: { value: atlasTexture },
        uvScale: { value: new THREE.Vector2(1 / grid, 1 / grid) },
        tintColor: { value: new THREE.Vector3(0.6, 0.6, 0.6) },
      },
      transparent: true,
      depthWrite: false,
      toneMapped: false,
      side: THREE.DoubleSide,
    })
  }, [atlasTexture, atlasManifest])

  // Pre-allocated typed arrays
  const buffers = useMemo(() => ({
    currentPositions: new Float32Array(MAX_INSTANCES * 3),
    targetPositions: new Float32Array(MAX_INSTANCES * 3),
    uvOffsets: new Float32Array(MAX_INSTANCES * 2),
    currentOpacity: new Float32Array(MAX_INSTANCES).fill(1),
    targetOpacity: new Float32Array(MAX_INSTANCES).fill(1),
    tintAmount: new Float32Array(MAX_INSTANCES),
    dummy: new THREE.Matrix4(),
    idToIndex: new Map(),
  }), [])

  // When images or atlas map changes, rebuild per-instance data
  useEffect(() => {
    if (!images || !meshRef.current) return
    const mesh = meshRef.current

    buffers.idToIndex.clear()

    for (let i = 0; i < count; i++) {
      const img = images[i]
      buffers.idToIndex.set(img.id, i)

      // Atlas UV offset
      const atlasInfo = atlasImageMap?.[img.id]
      if (atlasInfo) {
        buffers.uvOffsets[i * 2] = atlasInfo.u
        buffers.uvOffsets[i * 2 + 1] = atlasInfo.v
      } else {
        buffers.uvOffsets[i * 2] = 0
        buffers.uvOffsets[i * 2 + 1] = 0
      }

      // Init opacity
      buffers.currentOpacity[i] = 1.0
      buffers.targetOpacity[i] = 1.0
      buffers.tintAmount[i] = 0.0

      // Init position
      const pos = nodePositions?.[img.id]
      const x = ((pos?.[0] ?? 0.5) - 0.5) * POSITION_SCALE
      const y = ((pos?.[1] ?? 0.5) - 0.5) * POSITION_SCALE
      const z = ((pos?.[2] ?? 0.5) - 0.5) * POSITION_SCALE

      buffers.currentPositions[i * 3] = x
      buffers.currentPositions[i * 3 + 1] = y
      buffers.currentPositions[i * 3 + 2] = z
      buffers.targetPositions[i * 3] = x
      buffers.targetPositions[i * 3 + 1] = y
      buffers.targetPositions[i * 3 + 2] = z

      buffers.dummy.makeTranslation(x, y, z)
      mesh.setMatrixAt(i, buffers.dummy)
    }

    mesh.count = count
    mesh.instanceMatrix.needsUpdate = true
    // Set large bounding sphere so raycasting always passes the initial check
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 1000)
    if (mesh.boundingSphere) mesh.boundingSphere.set(new THREE.Vector3(0, 0, 0), 1000)

    // Attach instanced buffer attributes
    const uvAttr = new THREE.InstancedBufferAttribute(buffers.uvOffsets, 2)
    const opacityAttr = new THREE.InstancedBufferAttribute(buffers.currentOpacity, 1)
    const tintAttr = new THREE.InstancedBufferAttribute(buffers.tintAmount, 1)

    geometry.setAttribute('uvOffset', uvAttr)
    geometry.setAttribute('opacity', opacityAttr)
    geometry.setAttribute('tintAmount', tintAttr)
  }, [images, atlasImageMap, nodePositions, count])

  // When layout positions change, update targets
  useEffect(() => {
    if (!images || !nodePositions) return
    for (let i = 0; i < count; i++) {
      const img = images[i]
      const pos = nodePositions[img.id]
      if (pos) {
        buffers.targetPositions[i * 3] = (pos[0] - 0.5) * POSITION_SCALE
        buffers.targetPositions[i * 3 + 1] = (pos[1] - 0.5) * POSITION_SCALE
        buffers.targetPositions[i * 3 + 2] = (pos[2] - 0.5) * POSITION_SCALE
      }
    }
  }, [nodePositions, images, count])

  // When highlight/target changes, update opacity targets
  useEffect(() => {
    if (!images) return
    const highlightSet = highlightNodes ? new Set(highlightNodes) : null
    for (let i = 0; i < count; i++) {
      const img = images[i]
      const isHighlighted = highlightSet?.has(img.id)
      const isTarget = targetImage === img.id

      let opacity = 1.0
      if ((highlightSet || targetImage) && !isHighlighted && !isTarget) opacity = 0.1
      if (isHighlighted || isTarget) opacity = 1.0

      buffers.targetOpacity[i] = opacity
      buffers.tintAmount[i] = xRayMode ? 1.0 : 0.0
    }
    // Mark tint attribute dirty
    const tintAttr = geometry.getAttribute('tintAmount')
    if (tintAttr) tintAttr.needsUpdate = true
  }, [highlightNodes, targetImage, xRayMode, images, count])

  // Per-frame: lerp positions and opacities
  useFrame(() => {
    if (!meshRef.current || count === 0) return
    const mesh = meshRef.current

    let matrixDirty = false
    let opacityDirty = false

    for (let i = 0; i < count; i++) {
      const i3 = i * 3

      // Lerp position
      const cx = buffers.currentPositions[i3]
      const cy = buffers.currentPositions[i3 + 1]
      const cz = buffers.currentPositions[i3 + 2]
      const dx = buffers.targetPositions[i3] - cx
      const dy = buffers.targetPositions[i3 + 1] - cy
      const dz = buffers.targetPositions[i3 + 2] - cz

      if (Math.abs(dx) > 0.01 || Math.abs(dy) > 0.01 || Math.abs(dz) > 0.01) {
        buffers.currentPositions[i3] = cx + dx * LERP_FACTOR
        buffers.currentPositions[i3 + 1] = cy + dy * LERP_FACTOR
        buffers.currentPositions[i3 + 2] = cz + dz * LERP_FACTOR

        buffers.dummy.makeTranslation(
          buffers.currentPositions[i3],
          buffers.currentPositions[i3 + 1],
          buffers.currentPositions[i3 + 2]
        )
        mesh.setMatrixAt(i, buffers.dummy)
        matrixDirty = true
      }

      // Lerp opacity
      const co = buffers.currentOpacity[i]
      const dop = buffers.targetOpacity[i] - co
      if (Math.abs(dop) > 0.005) {
        buffers.currentOpacity[i] = co + dop * OPACITY_LERP
        opacityDirty = true
      }
    }

    if (matrixDirty) {
      mesh.instanceMatrix.needsUpdate = true
    }
    if (opacityDirty) {
      const attr = geometry.getAttribute('opacity')
      if (attr) attr.needsUpdate = true
    }
  })

  // Click handler
  const handleClick = (event) => {
    event.stopPropagation()
    const instanceId = event.instanceId
    if (instanceId !== undefined && images[instanceId]) {
      setTargetImage(images[instanceId].id)
    }
  }

  if (!images || count === 0 || !atlasTexture) return null

  return (
    <instancedMesh
      ref={meshRef}
      args={[geometry, material, MAX_INSTANCES]}
      onClick={handleClick}
      frustumCulled={false}
    />
  )
}
