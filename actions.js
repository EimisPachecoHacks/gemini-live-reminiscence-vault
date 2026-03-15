/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
*/
import useStore from './store'
import {BACKEND_URL} from './config'
import {computeLayout} from './layouts'

const get = useStore.getState
const set = useStore.setState

// Logging helper
const log = (area, msg, data) => {
  const timestamp = new Date().toLocaleTimeString()
  const prefix = `[${timestamp}] [${area}]`
  if (data !== undefined) {
    console.log(`${prefix} ${msg}`, data)
  } else {
    console.log(`${prefix} ${msg}`)
  }
}

// Set caption (user-facing status)
const setStatus = (msg) => {
  set(state => { state.caption = msg })
}

const fetchJson = async (url, label) => {
  const res = await fetch(url)
  if (!res.ok) {
    throw new Error(`${label} failed (${res.status})`)
  }
  return res.json()
}

const prependBackendUrl = (img) => ({
  ...img,
  url: img.url?.startsWith('/') ? `${BACKEND_URL}${img.url}` : img.url,
  fullUrl: img.fullUrl?.startsWith('/') ? `${BACKEND_URL}${img.fullUrl}` : img.fullUrl,
})

export const init = async () => {
  if (get().didInit) {
    return
  }

  set(state => {
    state.didInit = true
  })

  log('INIT', 'Loading images and atlas manifest...')
  const t0 = performance.now()

  try {
    // Load recent images + atlas manifest in parallel
    const [imagesRes, manifestRes] = await Promise.all([
      fetchJson(`${BACKEND_URL}/api/images/recent?limit=1000`, 'Recent images'),
      fetchJson('/atlas/manifest.json', 'Atlas manifest').catch(() => null),
    ])

    const imagesRaw = imagesRes.images || []
    const totalCount = imagesRes.total || imagesRaw.length

    const elapsed = ((performance.now() - t0) / 1000).toFixed(2)
    log('INIT', `Loaded ${imagesRaw.length} of ${totalCount} images in ${elapsed}s`)

    const images = imagesRaw.map(prependBackendUrl)

    // Build atlas lookup map
    let atlasImageMap = null
    if (manifestRes) {
      atlasImageMap = {}
      for (const atlas of manifestRes.atlases) {
        for (const img of atlas.images) {
          atlasImageMap[img.id] = {
            atlas: img.atlas,
            u: img.u,
            v: img.v,
            uSize: img.uSize,
            vSize: img.vSize,
          }
        }
      }
      log('INIT', `Atlas manifest loaded: ${manifestRes.totalImages} images in ${manifestRes.atlases.length} atlas(es)`)
    } else {
      log('INIT', 'No atlas manifest found. Run: cd backend && python generate_atlas.py')
    }

    // Compute default layout
    const spherePositions = computeLayout('sphere', images)

    set(state => {
      state.images = images
      state.defaultImages = images
      state.totalImageCount = totalCount
      state.atlasManifest = manifestRes
      state.atlasImageMap = atlasImageMap
      state.layouts = { sphere: spherePositions }
      state.nodePositions = spherePositions
      state.layout = 'sphere'
    })
  } catch (err) {
    log('INIT', `Error loading from backend: ${err.message}`)
    setStatus(`Failed to connect to backend at ${BACKEND_URL}. Is it running?`)
  }
}

export const setLayout = layout =>
  set(state => {
    state.layouts[layout] = computeLayout(layout, state.images)
    state.layout = layout
    state.nodePositions = state.layouts[layout]
  })

export const setSphereLayout = positions =>
  set(state => {
    state.layouts.sphere = positions
  })

const processOnDemand = async (pendingKeys, originalQuery) => {
  if (!pendingKeys || pendingKeys.length === 0) return

  log('ON-DEMAND', `Processing ${pendingKeys.length} archived images...`)

  try {
    const res = await fetch(`${BACKEND_URL}/api/process-on-demand`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_keys: pendingKeys, max_count: 20 })
    })
    const data = await res.json()
    log('ON-DEMAND', `Processed ${data.processed} images`)

    if (data.processed > 0) {
      // Re-run the original search to get merged results
      log('ON-DEMAND', `Re-searching "${originalQuery}" with newly processed images`)
      const searchRes = await fetch(`${BACKEND_URL}/api/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: originalQuery })
      })
      const searchData = await searchRes.json()
      log('ON-DEMAND', `Re-search found ${searchData.imageIds?.length || 0} total images`)

      const searchImages = (searchData.results || []).map(prependBackendUrl)
      const currentLayout = get().layout
      const newPositions = computeLayout(currentLayout, searchImages)

      set(state => {
        state.images = searchImages
        state.highlightNodes = searchData.imageIds
        state.nodePositions = newPositions
        state.layouts = { [currentLayout]: newPositions }
        state.caption = `Found ${searchImages.length} images for "${originalQuery}"`
      })
    }
  } catch (err) {
    log('ON-DEMAND', `On-demand processing error: ${err.message}`)
  }
}

export const sendQuery = async query => {
  log('SEARCH', `Backend search: "${query}"`)
  set(state => {
    state.isFetching = true
    state.targetImage = null
    state.resetCam = true
    state.caption = null
  })
  try {
    const res = await fetch(`${BACKEND_URL}/api/search`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    })
    const data = await res.json()
    log('SEARCH', `Found ${data.imageIds?.length || 0} matching images`)
    log('SEARCH', `Commentary: ${data.commentary}`)

    // Build visible set from search results
    const searchImages = (data.results || []).map(prependBackendUrl)
    const currentLayout = get().layout
    const newPositions = computeLayout(currentLayout, searchImages)

    const pendingCount = data.pendingCount || 0
    const caption = pendingCount > 0
      ? `Found ${searchImages.length} images for "${query}" — loading ${pendingCount} more...`
      : `Found ${searchImages.length} images for "${query}"`

    set(state => {
      state.images = searchImages
      state.isSearchActive = true
      state.highlightNodes = data.imageIds
      state.nodePositions = newPositions
      state.layouts = { [currentLayout]: newPositions }
      state.caption = caption
    })

    // Fire on-demand processing for pending archived images
    if (data.pendingKeys && data.pendingKeys.length > 0) {
      processOnDemand(data.pendingKeys, query)
    }
  } catch (err) {
    log('SEARCH', `Search error: ${err.message}`)
    setStatus(`Search failed: ${err.message}`)
  } finally {
    set(state => {
      state.isFetching = false
    })
  }
}

// Music controls
export const setMusicMood = (mood) =>
  set(state => {
    state.musicMood = mood
    state.musicPlaying = true
  })

export const stopMusic = () =>
  set(state => {
    state.musicPlaying = false
    state.musicMood = null
  })

export const clearQuery = () =>
  set(state => {
    const defaults = state.defaultImages
    if (defaults && state.isSearchActive) {
      state.images = defaults
      const positions = computeLayout(state.layout, defaults)
      state.nodePositions = positions
      state.layouts = { [state.layout]: positions }
    }
    state.isSearchActive = false
    state.highlightNodes = null
    state.caption = null
    state.targetImage = null
  })

export const resetView = () =>
  set(state => {
    const defaults = state.defaultImages
    if (defaults && state.isSearchActive) {
      state.images = defaults
      const positions = computeLayout(state.layout, defaults)
      state.nodePositions = positions
      state.layouts = { [state.layout]: positions }
    }
    state.isSearchActive = false
    state.highlightNodes = null
    state.targetImage = null
    state.caption = null
    state.xRayMode = false
    state.isTourActive = false
    state.resetCam = true
  })

export const setXRayMode = xRayMode =>
  set(state => {
    state.xRayMode = xRayMode
  })

export const setTargetImage = async targetImage => {
  if (targetImage === get().targetImage) {
    targetImage = null
  }

  set(state => {
    state.targetImage = targetImage
    state.isFetching = !!targetImage
    state.highlightNodes = null
  })

  if (!targetImage) {
    return
  }

  set(state => {
    state.isFetching = false
  })
}

export const toggleSidebar = () =>
  set(state => {
    state.isSidebarOpen = !state.isSidebarOpen
  })

export const setSidebarOpen = isOpen =>
  set(state => {
    state.isSidebarOpen = isOpen
  })

init()
