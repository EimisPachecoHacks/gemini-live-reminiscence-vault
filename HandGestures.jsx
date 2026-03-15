/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hand gesture control via MediaPipe — webcam overlay + gesture detection.
 * Updates store.activeGesture each frame for PhotoViz to consume.
 */
import { useRef, useEffect, useCallback, useState } from 'react'
import { FilesetResolver, GestureRecognizer } from '@mediapipe/tasks-vision'
import useStore from './store'

const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.2/wasm'
const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task'

const GESTURE_LABELS = {
  Thumb_Up: 'Rotate Up',
  Thumb_Down: 'Rotate Down',
  Victory: 'Rotate Right',
  Pointing_Up: 'Rotate Left',
  Closed_Fist: 'Zoom In',
  Open_Palm: 'Zoom Out',
}

const CROSSHAIR_RADIUS = 20
const CROSSHAIR_CIRCUMFERENCE = 2 * Math.PI * CROSSHAIR_RADIUS

// MediaPipe hand landmark connections for skeleton drawing
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],     // thumb
  [0,5],[5,6],[6,7],[7,8],     // index
  [0,9],[9,10],[10,11],[11,12],// middle
  [0,13],[13,14],[14,15],[15,16],// ring
  [0,17],[17,18],[18,19],[19,20],// pinky
  [5,9],[9,13],[13,17]          // palm
]

export default function HandGestures() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const recognizerRef = useRef(null)
  const runningRef = useRef(false)
  const rafIdRef = useRef(null)
  const activeGesture = useStore.use.activeGesture()
  const gestureSpeed = useStore.use.gestureSpeed()

  // Crosshair DOM refs (updated directly, no re-render)
  const crosshairRef = useRef(null)
  const progressRingRef = useRef(null)

  // Track previous gesture to avoid unnecessary setState calls
  const prevGestureRef = useRef(null)
  // Grace period: keep last gesture active briefly after detection drops
  const graceTimerRef = useRef(null)
  const GRACE_MS = 180
  // Throttle detection to ~30fps so Three.js render loop stays smooth
  const lastDetectTimeRef = useRef(0)
  const DETECT_INTERVAL_MS = 33
  // Crosshair persists longer than gesture detection to avoid flicker
  const crosshairActiveRef = useRef(false)
  const crosshairGraceRef = useRef(null)
  const CROSSHAIR_GRACE_MS = 800

  const drawSkeleton = useCallback((landmarks, canvas, video) => {
    const ctx = canvas.getContext('2d')
    const w = canvas.width
    const h = canvas.height

    ctx.clearRect(0, 0, w, h)

    // Map landmarks to canvas coords (mirrored)
    const pts = landmarks.map(lm => ({
      x: (1 - lm.x) * w,
      y: lm.y * h
    }))

    // Draw connections
    ctx.strokeStyle = 'rgba(255, 0, 255, 0.8)'
    ctx.lineWidth = 2
    for (const [i, j] of HAND_CONNECTIONS) {
      ctx.beginPath()
      ctx.moveTo(pts[i].x, pts[i].y)
      ctx.lineTo(pts[j].x, pts[j].y)
      ctx.stroke()
    }

    // Draw joints
    ctx.fillStyle = 'rgba(0, 255, 255, 0.9)'
    for (const pt of pts) {
      ctx.beginPath()
      ctx.arc(pt.x, pt.y, 3, 0, 2 * Math.PI)
      ctx.fill()
    }
  }, [])

  const detect = useCallback(() => {
    if (!runningRef.current || !recognizerRef.current || !videoRef.current) return
    const video = videoRef.current
    if (video.readyState < 2) {
      rafIdRef.current = requestAnimationFrame(detect)
      return
    }

    // Throttle: skip frames to keep Three.js render loop smooth
    const now = performance.now()
    if (now - lastDetectTimeRef.current < DETECT_INTERVAL_MS) {
      rafIdRef.current = requestAnimationFrame(detect)
      return
    }
    lastDetectTimeRef.current = now

    const results = recognizerRef.current.recognizeForVideo(video, now)

    // Draw skeleton
    if (canvasRef.current && results.landmarks?.length > 0) {
      drawSkeleton(results.landmarks[0], canvasRef.current, video)
    } else if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d')
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height)
    }

    const gesture = results.gestures?.[0]?.[0]

    if (gesture && gesture.score > 0.5 && GESTURE_LABELS[gesture.categoryName]) {
      const name = gesture.categoryName
      // Clear any pending grace timer — we have a valid gesture
      if (graceTimerRef.current) {
        clearTimeout(graceTimerRef.current)
        graceTimerRef.current = null
      }
      // Only update store when gesture actually changes
      if (prevGestureRef.current !== name) {
        prevGestureRef.current = name
        useStore.setState(state => { state.activeGesture = name })
      }
    } else {
      // No gesture detected — use grace period before clearing
      if (prevGestureRef.current !== null && !graceTimerRef.current) {
        graceTimerRef.current = setTimeout(() => {
          prevGestureRef.current = null
          useStore.setState(state => { state.activeGesture = null })
          graceTimerRef.current = null
        }, GRACE_MS)
      }
    }

    // Fingertip crosshair: persists as long as hand is visible after Pointing_Up
    const currentGesture = prevGestureRef.current
    const hasLandmarks = results.landmarks?.length > 0
    const isPointing = currentGesture === 'Pointing_Up'

    // Activate crosshair when Pointing_Up is detected
    if (isPointing && hasLandmarks) {
      crosshairActiveRef.current = true
      // Clear any pending hide timer
      if (crosshairGraceRef.current) {
        clearTimeout(crosshairGraceRef.current)
        crosshairGraceRef.current = null
      }
    }
    // Start grace timer when gesture drops but hand is still visible
    if (!isPointing && crosshairActiveRef.current && !crosshairGraceRef.current) {
      crosshairGraceRef.current = setTimeout(() => {
        crosshairActiveRef.current = false
        crosshairGraceRef.current = null
        if (crosshairRef.current) crosshairRef.current.style.display = 'none'
        if (useStore.getState().fingerTip) {
          useStore.setState(state => {
            state.fingerTip = null
            state.fingerHoverProgress = 0
          })
        }
      }, CROSSHAIR_GRACE_MS)
    }
    // Hide immediately if hand disappears entirely
    if (!hasLandmarks && crosshairActiveRef.current) {
      crosshairActiveRef.current = false
      if (crosshairGraceRef.current) {
        clearTimeout(crosshairGraceRef.current)
        crosshairGraceRef.current = null
      }
      if (crosshairRef.current) crosshairRef.current.style.display = 'none'
      if (useStore.getState().fingerTip) {
        useStore.setState(state => {
          state.fingerTip = null
          state.fingerHoverProgress = 0
        })
      }
    }

    // Update crosshair position while active (even during grace period)
    // Uses "object-fit: cover" math like the original app for accurate mapping
    if (crosshairActiveRef.current && hasLandmarks) {
      const tip = results.landmarks[0][8]
      const vw = video.videoWidth || 320
      const vh = video.videoHeight || 240
      const screenW = window.innerWidth
      const screenH = window.innerHeight

      // "cover" scale: same math as CSS object-fit:cover
      const scale = Math.max(screenW / vw, screenH / vh)
      const vW = vw * scale
      const vH = vh * scale
      const offsetX = (screenW - vW) / 2
      const offsetY = (screenH - vH) / 2

      // Map landmark to screen pixels (mirror X for natural left-right)
      const px = (1 - tip.x) * vW + offsetX
      const py = tip.y * vH + offsetY

      // Position crosshair with translate3d (GPU-accelerated)
      if (crosshairRef.current) {
        crosshairRef.current.style.transform = `translate3d(${px}px, ${py}px, 0)`
        crosshairRef.current.style.display = 'block'
      }

      const progress = useStore.getState().fingerHoverProgress || 0
      if (progressRingRef.current) {
        progressRingRef.current.setAttribute(
          'stroke-dashoffset',
          String(CROSSHAIR_CIRCUMFERENCE * (1 - progress))
        )
      }

      // Store as normalized 0-1 screen coords for PhotoViz raycasting
      const sx = px / screenW
      const sy = py / screenH
      useStore.setState(state => { state.fingerTip = [sx, sy] })
    }

    rafIdRef.current = requestAnimationFrame(detect)
  }, [drawSkeleton])

  useEffect(() => {
    let stream = null

    const init = async () => {
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: 640, height: 480 }
        })
        if (videoRef.current) {
          videoRef.current.srcObject = stream
        }

        const vision = await FilesetResolver.forVisionTasks(WASM_URL)
        recognizerRef.current = await GestureRecognizer.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
          runningMode: 'VIDEO',
          numHands: 1,
        })

        runningRef.current = true
        detect()
      } catch (err) {
        console.error('[GESTURES] Init failed:', err)
        useStore.setState(state => { state.gestureControl = false })
      }
    }

    init()

    return () => {
      runningRef.current = false
      if (rafIdRef.current) cancelAnimationFrame(rafIdRef.current)
      if (graceTimerRef.current) clearTimeout(graceTimerRef.current)
      if (crosshairGraceRef.current) clearTimeout(crosshairGraceRef.current)
      useStore.setState(state => {
        state.activeGesture = null
        state.fingerTip = null
        state.fingerHoverProgress = 0
      })
      if (stream) stream.getTracks().forEach(t => t.stop())
      if (videoRef.current) videoRef.current.srcObject = null
      if (recognizerRef.current) {
        recognizerRef.current.close()
        recognizerRef.current = null
      }
    }
  }, [detect])

  return (
    <div className="gesture-overlay">
      {/* Full-screen crosshair target — positioned via DOM ref */}
      <div ref={crosshairRef} className="finger-crosshair" style={{ display: 'none' }}>
        <svg width="50" height="50" viewBox="0 0 50 50">
          {/* Background ring */}
          <circle cx="25" cy="25" r={CROSSHAIR_RADIUS} fill="none"
            stroke="rgba(0,255,255,0.2)" strokeWidth="2" />
          {/* Progress ring — fills as hover timer progresses */}
          <circle ref={progressRingRef} cx="25" cy="25" r={CROSSHAIR_RADIUS}
            fill="none" stroke="cyan" strokeWidth="2.5"
            strokeDasharray={CROSSHAIR_CIRCUMFERENCE}
            strokeDashoffset={CROSSHAIR_CIRCUMFERENCE}
            strokeLinecap="round" transform="rotate(-90 25 25)" />
          {/* Crosshair lines */}
          <line x1="25" y1="5" x2="25" y2="18" stroke="cyan" strokeWidth="1" opacity="0.6" />
          <line x1="25" y1="32" x2="25" y2="45" stroke="cyan" strokeWidth="1" opacity="0.6" />
          <line x1="5" y1="25" x2="18" y2="25" stroke="cyan" strokeWidth="1" opacity="0.6" />
          <line x1="32" y1="25" x2="45" y2="25" stroke="cyan" strokeWidth="1" opacity="0.6" />
          {/* Center dot */}
          <circle cx="25" cy="25" r="2" fill="cyan" />
        </svg>
      </div>

      <div className="gesture-cam-wrap">
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="gesture-webcam"
        />
        <canvas
          ref={canvasRef}
          width={320}
          height={240}
          className="gesture-canvas"
        />
      </div>
      {activeGesture && (
        <div className="gesture-label">
          {GESTURE_LABELS[activeGesture] || activeGesture}
        </div>
      )}
      <div className="gesture-speed">
        <span className="gesture-speed-label">Speed</span>
        <input
          type="range"
          min="1"
          max="10"
          value={gestureSpeed}
          onChange={e => useStore.setState(s => { s.gestureSpeed = Number(e.target.value) })}
          className="gesture-speed-slider"
        />
        <span className="gesture-speed-value">{gestureSpeed}</span>
      </div>
    </div>
  )
}
