/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * NearbyTextLabels — Distance-based LOD for text labels.
 * Only renders Text components for images near the camera (max 10).
 * Visible only in X-ray mode.
 */
import { useState, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { Billboard, Text } from '@react-three/drei'
import * as THREE from 'three'
import useStore from './store'

const LABEL_DISTANCE = 50
const MAX_LABELS = 10
const CHECK_EVERY = 10 // frames

export default function NearbyTextLabels() {
  const { camera } = useThree()
  const [nearby, setNearby] = useState([])
  const frameCount = useRef(0)
  const posVec = useRef(new THREE.Vector3())

  const images = useStore.use.images()
  const nodePositions = useStore.use.nodePositions()
  const xRayMode = useStore.use.xRayMode()

  useFrame(() => {
    frameCount.current++
    if (frameCount.current % CHECK_EVERY !== 0) return
    if (!images || !nodePositions || !xRayMode) {
      if (nearby.length > 0) setNearby([])
      return
    }

    const camPos = camera.position
    const candidates = []

    for (const img of images) {
      const pos = nodePositions[img.id]
      if (!pos) continue
      posVec.current.set(
        (pos[0] - 0.5) * 600,
        (pos[1] - 0.5) * 600,
        (pos[2] - 0.5) * 600
      )
      const dist = posVec.current.distanceTo(camPos)
      if (dist < LABEL_DISTANCE) {
        candidates.push({ img, x: posVec.current.x, y: posVec.current.y, z: posVec.current.z, dist })
      }
    }

    candidates.sort((a, b) => a.dist - b.dist)
    setNearby(candidates.slice(0, MAX_LABELS))
  })

  return (
    <>
      {nearby.map(({ img, x, y, z }) => (
        <Billboard key={img.id} position={[x, y, z]}>
          <Text
            fontSize={1}
            color="white"
            anchorX="start"
            anchorY="middle"
            position={[-6, 0, 1]}
            maxWidth={12}
            fillOpacity={1}
          >
            {img.description ? img.description.split('.')[0] + '.' : 'Photo'}
          </Text>
        </Billboard>
      ))}
    </>
  )
}
