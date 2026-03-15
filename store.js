/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
*/
import 'immer'
import {create} from 'zustand'
import {immer} from 'zustand/middleware/immer'
import {createSelectorFunctions} from 'auto-zustand-selectors-hook'

export default createSelectorFunctions(
  create(
    immer(() => ({
      didInit: false,
      images: null,
      defaultImages: null,
      totalImageCount: 0,
      isSearchActive: false,
      atlasManifest: null,
      atlasImageMap: null,
      layout: 'sphere',
      layouts: null,
      nodePositions: null,
      highlightNodes: null,
      isFetching: false,
      isSidebarOpen: false,
      xRayMode: false,
      targetImage: null,
      caption: null,
      resetCam: false,
      musicMood: null,
      musicPlaying: false,
      voiceConnected: false,
      gestureControl: false,
      activeGesture: null,
      gestureSpeed: 3,
      fingerTip: null,
      fingerHoverProgress: 0,
      isTourActive: false,
    }))
  )
)