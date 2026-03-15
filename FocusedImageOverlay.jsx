/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * FocusedImageOverlay — Renders a full-res image on top of the focused
 * instance when targetImage is set. 1 draw call when active, 0 otherwise.
 */
import { useRef, useState, useEffect } from 'react'
import { Billboard } from '@react-three/drei'
import * as THREE from 'three'
import useStore from './store'

export default function FocusedImageOverlay() {
  const targetImage = useStore.use.targetImage()
  const nodePositions = useStore.use.nodePositions()
  const images = useStore.use.images()

  const [fullTexture, setFullTexture] = useState(null)
  const loaderRef = useRef(new THREE.TextureLoader())
  const prevTargetRef = useRef(null)
  const texRef = useRef(null)

  useEffect(() => {
    if (!targetImage) {
      if (texRef.current) {
        texRef.current.dispose()
        texRef.current = null
      }
      setFullTexture(null)
      prevTargetRef.current = null
      return
    }

    if (targetImage === prevTargetRef.current) return
    prevTargetRef.current = targetImage

    const img = images?.find(i => i.id === targetImage)
    if (!img?.fullUrl) return

    loaderRef.current.load(img.fullUrl, (tex) => {
      if (texRef.current) texRef.current.dispose()
      tex.colorSpace = THREE.SRGBColorSpace
      texRef.current = tex
      setFullTexture(tex)
    })
  }, [targetImage, images])

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (texRef.current) texRef.current.dispose()
    }
  }, [])

  if (!targetImage || !fullTexture || !nodePositions?.[targetImage]) return null

  const pos = nodePositions[targetImage]
  const x = (pos[0] - 0.5) * 600
  const y = (pos[1] - 0.5) * 600
  const z = (pos[2] - 0.5) * 600

  return (
    <Billboard position={[x, y, z]}>
      <mesh scale={[16.5, 16.5, 1]} renderOrder={1} raycast={() => {}}>
        <planeGeometry />
        <meshBasicMaterial
          map={fullTexture}
          transparent
          depthTest={false}
        />
      </mesh>
    </Billboard>
  )
}
