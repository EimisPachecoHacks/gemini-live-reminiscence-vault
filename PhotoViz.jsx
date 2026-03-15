/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
*/
import {Canvas, useFrame, useThree} from '@react-three/fiber'
import {TrackballControls, Stars} from '@react-three/drei'
import {useRef, useState, useEffect} from 'react'
import * as THREE from 'three'
import useStore from './store'
import InstancedPhotos from './InstancedPhotos'
import NearbyTextLabels from './NearbyTextLabels'
import FocusedImageOverlay from './FocusedImageOverlay'
import {setTargetImage} from './actions'

// Simple tween utility to replace motion's animate()
function tweenValue(from, to, { duration = 0.8, onUpdate }) {
  const startTime = performance.now()
  const durationMs = duration * 1000
  let cancelled = false

  function easeInOut(t) {
    return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t
  }

  const finished = new Promise((resolve) => {
    function tick() {
      if (cancelled) { resolve(); return }
      const elapsed = performance.now() - startTime
      const progress = Math.min(elapsed / durationMs, 1)
      const easedProgress = easeInOut(progress)
      const value = from + (to - from) * easedProgress
      if (onUpdate) onUpdate(value)
      if (progress < 1) {
        requestAnimationFrame(tick)
      } else {
        resolve()
      }
    }
    requestAnimationFrame(tick)
  })

  return { finished, stop: () => { cancelled = true } }
}

function SceneContent() {
  const images = useStore.use.images()
  const nodePositions = useStore.use.nodePositions()
  const layout = useStore.use.layout()
  const highlightNodes = useStore.use.highlightNodes()
  const targetImage = useStore.use.targetImage()
  const xRayMode = useStore.use.xRayMode()
  const resetCam = useStore.use.resetCam()
  const {camera} = useThree()
  const groupRef = useRef()
  const controlsRef = useRef()
  const [isAutoRotating, setIsAutoRotating] = useState(false)
  const inactivityTimerRef = useRef(null)
  const rotationVelocityRef = useRef(0)

  // Track active tweens so we can cancel on re-trigger
  const activeTweensRef = useRef([])

  // Pre-allocated vector for gesture zoom (avoid GC pressure)
  const _forward = useRef(new THREE.Vector3())

  // Finger-pointing raycaster for image selection
  const raycasterRef = useRef(new THREE.Raycaster())
  const hoveredImageRef = useRef(null)
  const hoverStartRef = useRef(0)
  const HOVER_SELECT_MS = 3000

  const cameraDistance = 25
  const targetSpeed = 0.1
  const acceleration = 0.5

  /** Cancel all running tweens and clear the list. */
  const cancelTweens = () => {
    for (const tween of activeTweensRef.current) tween.stop()
    activeTweensRef.current = []
  }

  const restartInactivityTimer = () => {
    clearTimeout(inactivityTimerRef.current)
    inactivityTimerRef.current = setTimeout(() => {
      // setIsAutoRotating(true)
    }, 33333)
  }

  const handleInteractionStart = () => {
    setIsAutoRotating(false)
    clearTimeout(inactivityTimerRef.current)
    rotationVelocityRef.current = 0
  }

  const handleInteractionEnd = () => {
    restartInactivityTimer()
    if (camera && controlsRef.current) {
      const p = camera.position
      const t = controlsRef.current.target
      const r = groupRef.current ? groupRef.current.rotation : {x:0,y:0,z:0}
      console.log(`[CAM] layout="${layout}" position=[${Math.round(p.x)}, ${Math.round(p.y)}, ${Math.round(p.z)}] target=[${Math.round(t.x)}, ${Math.round(t.y)}, ${Math.round(t.z)}] groupRot=[${r.x.toFixed(2)}, ${r.y.toFixed(2)}, ${r.z.toFixed(2)}]`)
    }
  }

  // Clean up timer on unmount
  useEffect(() => {
    return () => {
      clearTimeout(inactivityTimerRef.current)
      cancelTweens()
    }
  }, [])

  useEffect(() => {
    if (
      targetImage &&
      nodePositions &&
      layout &&
      camera &&
      controlsRef.current &&
      groupRef.current
    ) {
      setIsAutoRotating(false)
      clearTimeout(inactivityTimerRef.current)
      rotationVelocityRef.current = 0

      // Cancel any in-progress camera tweens
      cancelTweens()

      const nodePos = nodePositions[targetImage]
      if (!nodePos) {
        console.warn(`No node position found for targetImage: ${targetImage}`)
        return
      }

      const nodeLocalX = (nodePos[0] - 0.5) * 600
      const nodeLocalY = (nodePos[1] - 0.5) * 600
      const nodeLocalZ = ((nodePos[2] || 0) - 0.5) * 600

      const groupRotationY = groupRef.current.rotation.y
      const groupPositionZ = groupRef.current.position.z

      const targetNodeWorldVec = {
        x:
          nodeLocalX * Math.cos(groupRotationY) -
          nodeLocalZ * Math.sin(groupRotationY),
        y: nodeLocalY,
        z:
          nodeLocalX * Math.sin(groupRotationY) +
          nodeLocalZ * Math.cos(groupRotationY) +
          groupPositionZ
      }

      // Slow cinematic camera when touring, fast when clicking
      const touring = useStore.getState().isTourActive
      const duration = touring ? 4.0 : 0.8

      const currentControlsTarget = controlsRef.current.target.clone()
      const controlsTargetAnimations = [
        tweenValue(currentControlsTarget.x, targetNodeWorldVec.x, {
          duration,
          onUpdate: latest => {
            if (controlsRef.current) controlsRef.current.target.x = latest
          }
        }),
        tweenValue(currentControlsTarget.y, targetNodeWorldVec.y, {
          duration,
          onUpdate: latest => {
            if (controlsRef.current) controlsRef.current.target.y = latest
          }
        }),
        tweenValue(currentControlsTarget.z, targetNodeWorldVec.z, {
          duration,
          onUpdate: latest => {
            if (controlsRef.current) controlsRef.current.target.z = latest
          }
        })
      ]

      const offsetDirection = camera.position
        .clone()
        .sub(controlsRef.current.target)

      if (offsetDirection.lengthSq() === 0) {
        offsetDirection.set(0, 0, 1)
      }
      offsetDirection.normalize().multiplyScalar(cameraDistance)

      const targetCameraPositionVec = {
        x: targetNodeWorldVec.x + offsetDirection.x,
        y: targetNodeWorldVec.y + offsetDirection.y,
        z: targetNodeWorldVec.z + offsetDirection.z
      }

      const cameraPositionAnimations = [
        tweenValue(camera.position.x, targetCameraPositionVec.x, {
          duration,
          onUpdate: latest => (camera.position.x = latest)
        }),
        tweenValue(camera.position.y, targetCameraPositionVec.y, {
          duration,
          onUpdate: latest => (camera.position.y = latest)
        }),
        tweenValue(camera.position.z, targetCameraPositionVec.z, {
          duration,
          onUpdate: latest => (camera.position.z = latest)
        })
      ]

      const allAnimations = [
        ...controlsTargetAnimations,
        ...cameraPositionAnimations
      ]
      activeTweensRef.current = allAnimations

      Promise.all(allAnimations.map(a => a.finished)).then(() => {
        if (controlsRef.current && camera) {
          camera.position.set(
            targetCameraPositionVec.x,
            targetCameraPositionVec.y,
            targetCameraPositionVec.z
          )
          controlsRef.current.target.set(
            targetNodeWorldVec.x,
            targetNodeWorldVec.y,
            targetNodeWorldVec.z
          )
        }
        // Clear references so finished tweens can be GC'd
        activeTweensRef.current = []
      })

    } else if (!targetImage) {
      restartInactivityTimer()
    }
  }, [targetImage, nodePositions, layout, camera, controlsRef, groupRef])

  useEffect(() => {
    const controls = controlsRef.current
    // Reel layout: position camera at the tunnel mouth, looking deeper in
    const isTunnel = layout === 'tunnel' || layout === 'ellipse'
    const targetLayoutPosition = layout === 'helix' ? [50, 480, 60] : layout === 'cascade' ? [60, 150, 480] : layout === 'wave' ? [94, 267, -413] : layout === 'reel' ? [0, 0, 420] : layout === 'vortex' ? [0, 0, 400] : layout === 'ribbon' ? [0, 0, 500] : layout === 'tunnel' ? [0, 0, 480] : layout === 'ellipse' ? [0, 0, 430] : [0, 0, 560]
    const targetControlsTarget = layout === 'reel' || isTunnel ? [0, 0, -150] : [0, 0, 0]
    const duration = 0.8

    // Cancel previous layout transition tweens
    cancelTweens()

    if (controls && camera) {
      const currentCameraTarget = controls.target.clone()

      const cameraAndTargetAnimations = [
        tweenValue(camera.position.x, targetLayoutPosition[0], {
          duration,
          onUpdate: latest => (camera.position.x = latest)
        }),
        tweenValue(camera.position.y, targetLayoutPosition[1], {
          duration,
          onUpdate: latest => (camera.position.y = latest)
        }),
        tweenValue(camera.position.z, targetLayoutPosition[2], {
          duration,
          onUpdate: latest => (camera.position.z = latest)
        }),
        tweenValue(currentCameraTarget.x, targetControlsTarget[0], {
          duration,
          onUpdate: latest => {
            if (controlsRef.current) controlsRef.current.target.x = latest
          }
        }),
        tweenValue(currentCameraTarget.y, targetControlsTarget[1], {
          duration,
          onUpdate: latest => {
            if (controlsRef.current) controlsRef.current.target.y = latest
          }
        }),
        tweenValue(currentCameraTarget.z, targetControlsTarget[2], {
          duration,
          onUpdate: latest => {
            if (controlsRef.current) controlsRef.current.target.z = latest
          }
        })
      ]
      activeTweensRef.current = cameraAndTargetAnimations

      Promise.all(cameraAndTargetAnimations.map(a => a.finished)).then(() => {
        if (controlsRef.current && camera) {
          camera.position.set(...targetLayoutPosition)
          controlsRef.current.target.set(...targetControlsTarget)
        }
        activeTweensRef.current = []
      })
    }

    if (groupRef.current) {
      const targetZ = layout === 'cluster3d' ? -300 : layout === 'grid' ? 150 : layout === 'reel' ? 0 : 0
      // These group tweens are fire-and-forget (short, non-conflicting)
      tweenValue(groupRef.current.position.z, targetZ, {
        duration,
        onUpdate: latest => { if (groupRef.current) groupRef.current.position.z = latest }
      })
      tweenValue(groupRef.current.rotation.x, 0, {
        duration,
        onUpdate: latest => { if (groupRef.current) groupRef.current.rotation.x = latest }
      })
      tweenValue(groupRef.current.rotation.y, 0, {
        duration,
        onUpdate: latest => { if (groupRef.current) groupRef.current.rotation.y = latest }
      })
      tweenValue(groupRef.current.rotation.z, 0, {
        duration,
        onUpdate: latest => { if (groupRef.current) groupRef.current.rotation.z = latest }
      })
    }
    useStore.setState(state=>{
      state.resetCam = false;
    })
  }, [layout, camera, resetCam])

  useFrame((_, delta) => {
    let currentVelocity = rotationVelocityRef.current

    if (isAutoRotating) {
      currentVelocity += (targetSpeed - currentVelocity) * acceleration * delta
    } else {
      currentVelocity += (0 - currentVelocity) * acceleration * delta
    }

    rotationVelocityRef.current = currentVelocity

    if (
      groupRef.current &&
      Math.abs(currentVelocity) > 0.0001 &&
      layout !== 'grid' &&
      layout !== 'reel' &&
      layout !== 'tunnel' &&
      layout !== 'ellipse'
    ) {
      groupRef.current.rotation.y += currentVelocity * delta
    }

    // Hand gesture → rotate group in place (like spinning a globe) + zoom
    // Read directly from store to avoid React re-renders on every frame
    const { activeGesture, gestureSpeed, fingerTip } = useStore.getState()
    let fingerHitImage = false // tracks whether Pointing_Up is selecting an image
    if (activeGesture && groupRef.current && controlsRef.current && camera) {
      const speedMul = gestureSpeed * 0.1
      const rotSpeed = 0.8 * speedMul * delta
      const dist = camera.position.distanceTo(controlsRef.current.target)
      const zoomFactor = 0.5 * speedMul * delta
      const forward = _forward.current.subVectors(camera.position, controlsRef.current.target).normalize()

      switch (activeGesture) {
        case 'Thumb_Up':    groupRef.current.rotation.x -= rotSpeed; break
        case 'Thumb_Down':  groupRef.current.rotation.x += rotSpeed; break
        case 'Victory':     groupRef.current.rotation.y += rotSpeed; break
        case 'Closed_Fist':
          camera.position.addScaledVector(forward, -dist * zoomFactor)
          break
        case 'Open_Palm':
          camera.position.addScaledVector(forward, dist * zoomFactor)
          break
        // Pointing_Up: handled below — rotates left unless hovering an image
      }
    }

    // Finger pointing → raycast to select image after 3s hover
    if (fingerTip && groupRef.current) {
      const ndcX = fingerTip[0] * 2 - 1
      const ndcY = -(fingerTip[1] * 2 - 1)
      raycasterRef.current.setFromCamera({ x: ndcX, y: ndcY }, camera)
      const intersects = raycasterRef.current.intersectObjects(groupRef.current.children, true)

      let hitImageId = null
      if (intersects.length > 0) {
        const hit = intersects[0]
        // InstancedMesh: use instanceId to look up image
        if (hit.instanceId !== undefined) {
          const visibleImages = useStore.getState().images
          if (visibleImages?.[hit.instanceId]) {
            hitImageId = visibleImages[hit.instanceId].id
          }
        }
      }

      if (hitImageId) {
        fingerHitImage = true
        if (hoveredImageRef.current === hitImageId) {
          // Same image — check elapsed time
          const elapsed = performance.now() - hoverStartRef.current
          useStore.setState(state => {
            state.fingerHoverProgress = Math.min(elapsed / HOVER_SELECT_MS, 1)
          })
          if (elapsed >= HOVER_SELECT_MS) {
            setTargetImage(hitImageId)
            hoveredImageRef.current = null
            hoverStartRef.current = 0
            useStore.setState(state => { state.fingerHoverProgress = 0 })
          }
        } else {
          // New image — reset timer
          hoveredImageRef.current = hitImageId
          hoverStartRef.current = performance.now()
          useStore.setState(state => { state.fingerHoverProgress = 0 })
        }
      } else {
        // No image hit — reset
        if (hoveredImageRef.current) {
          hoveredImageRef.current = null
          hoverStartRef.current = 0
          useStore.setState(state => { state.fingerHoverProgress = 0 })
        }
      }
    } else if (!fingerTip && hoveredImageRef.current) {
      // Finger gone — reset hover state
      hoveredImageRef.current = null
      hoverStartRef.current = 0
      useStore.setState(state => { state.fingerHoverProgress = 0 })
    }

    // Pointing_Up rotates left when NOT hovering over an image
    if (activeGesture === 'Pointing_Up' && !fingerHitImage && groupRef.current) {
      const speedMul = gestureSpeed * 0.1
      const rotSpeed = 0.8 * speedMul * delta
      groupRef.current.rotation.y -= rotSpeed
    }

    if (controlsRef.current) {
      controlsRef.current.update()
    }
  })

  return (
    <>
      <color attach="background" args={['#030108']} />
      <fog attach="fog" args={['#030108', 800, 2000]} />
      <Stars radius={400} depth={150} count={10000} factor={5} saturation={0.15} fade speed={0.2} />
      <ambientLight intensity={2.3} />
      <TrackballControls
        ref={controlsRef}
        onStart={handleInteractionStart}
        onEnd={handleInteractionEnd}
        minDistance={20}
        maxDistance={1000}
        noPan
      />
      <group ref={groupRef}>
        <InstancedPhotos />
        <NearbyTextLabels />
        <FocusedImageOverlay />
      </group>
    </>
  )
}

export default function PhotoViz() {
  return (
    <Canvas
      camera={{position: [0, 0, 560], near: 0.1, far: 10000}}
      onPointerMissed={() => setTargetImage(null)}
    >
      <SceneContent />
    </Canvas>
  )
}
