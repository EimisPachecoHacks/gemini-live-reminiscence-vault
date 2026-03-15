/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
*/
import { useRef, useState, useEffect } from "react";
import c from "clsx";
import PhotoViz from "./PhotoViz";
import useStore from "./store";
import Sidebar from "./Sidebar";
import HandGestures from "./HandGestures";
import { BACKEND_URL } from "./config";
import { playMoodMusic, stopMusic as stopMusicPlayer, setVolume } from "./music";

import {
  setLayout,
  sendQuery,
  clearQuery,
  setXRayMode,
  toggleSidebar,
  setMusicMood,
  stopMusic,
  resetView,
} from "./actions";

// Voice agent logging
const vlog = (msg, data) => {
  const t = new Date().toLocaleTimeString()
  if (data !== undefined) {
    console.log(`[${t}] [VOICE] ${msg}`, data)
  } else {
    console.log(`[${t}] [VOICE] ${msg}`)
  }
}

const searchPresets = [
  'winter',
  'mathematical concepts',
  'underwater animals',
  'circular shapes'
]

export default function App() {
  const images = useStore.use.images();
  const layout = useStore.use.layout();
  const isFetching = useStore.use.isFetching();
  const xRayMode = useStore.use.xRayMode();
  const caption = useStore.use.caption();
  const isSidebarOpen = useStore.use.isSidebarOpen();
  const highlightNodes = useStore.use.highlightNodes();
  const musicMood = useStore.use.musicMood();
  const musicPlaying = useStore.use.musicPlaying();
  const gestureControl = useStore.use.gestureControl();

  const [value, setValue] = useState("");
  const [searchPresetIdx, setSearchPresetIdx] = useState(0)
  const [voiceStatus, setVoiceStatus] = useState(""); // "connecting", "listening", "processing", ""
  const inputRef = useRef(null);

  // Auto-tour state
  const [isTourActive, setIsTourActive] = useState(false);
  const tourTimerRef = useRef(null);
  const tourIndexRef = useRef(0);
  const tourNodesRef = useRef([]);
  const [tourCurrent, setTourCurrent] = useState(0);
  const TOUR_INTERVAL_MS = 10000; // 10s per image — slow cinematic pace

  // WebSocket voice state
  const [isLive, setIsLive] = useState(false);
  const wsRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const streamRef = useRef(null);
  const audioContextRef = useRef(null);
  const audioQueueRef = useRef([]);
  const isPlayingRef = useRef(false);

  useEffect(() => {
    const interval = setInterval(() =>
      setSearchPresetIdx(n => n === searchPresets.length - 1 ? 0 : n + 1)
    , 5000)

    return () => {
      clearInterval(interval)
      // Clean up audio and WebSocket resources on unmount
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.close()
      }
      if (scriptNodeRef.current) scriptNodeRef.current.disconnect()
      if (sourceNodeRef.current) sourceNodeRef.current.disconnect()
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop())
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close()
      }
      audioQueueRef.current = []
    }
  }, [])

  // Sync music mood changes with music player
  useEffect(() => {
    if (musicPlaying && musicMood) {
      playMoodMusic(musicMood);
    } else if (!musicPlaying) {
      stopMusicPlayer();
    }
  }, [musicMood, musicPlaying]);

  // Stop tour when highlights are cleared
  useEffect(() => {
    if (!highlightNodes && isTourActive) {
      stopTour();
    }
  }, [highlightNodes]);

  // Clean up tour timer on unmount
  useEffect(() => {
    return () => {
      if (tourTimerRef.current) clearInterval(tourTimerRef.current);
    };
  }, []);

  const startTour = () => {
    if (!highlightNodes || highlightNodes.length === 0) return;
    const nodes = [...highlightNodes];
    tourNodesRef.current = nodes;
    tourIndexRef.current = 0;
    setTourCurrent(0);
    setIsTourActive(true);

    // Navigate to first image (set targetImage directly to keep highlights)
    useStore.setState(state => {
      state.targetImage = nodes[0];
      state.isTourActive = true;
    });

    tourTimerRef.current = setInterval(() => {
      tourIndexRef.current++;
      if (tourIndexRef.current >= tourNodesRef.current.length) {
        tourIndexRef.current = 0; // loop
      }
      const idx = tourIndexRef.current;
      setTourCurrent(idx);
      useStore.setState(state => {
        state.targetImage = tourNodesRef.current[idx];
      });
    }, TOUR_INTERVAL_MS);
  };

  const stopTour = () => {
    setIsTourActive(false);
    setTourCurrent(0);
    if (tourTimerRef.current) {
      clearInterval(tourTimerRef.current);
      tourTimerRef.current = null;
    }
    useStore.setState(state => {
      state.targetImage = null;
      state.isTourActive = false;
    });
  };

  const toggleTour = () => {
    if (isTourActive) {
      stopTour();
    } else {
      startTour();
    }
  };

  // Show activity: spinner is visible when fetching OR voice is processing
  const showSpinner = isFetching || voiceStatus === "connecting" || voiceStatus === "processing";

  // Play queued audio data from WebSocket TTS responses
  const playNextAudio = async () => {
    if (isPlayingRef.current || audioQueueRef.current.length === 0) return;
    isPlayingRef.current = true;

    while (audioQueueRef.current.length > 0) {
      const audioData = audioQueueRef.current.shift();
      try {
        if (!audioContextRef.current || audioContextRef.current.state === 'closed') {
          audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)();
        }
        const ctx = audioContextRef.current;
        if (ctx.state === 'suspended') await ctx.resume();

        const audioBuffer = await ctx.decodeAudioData(audioData.slice(0));
        const source = ctx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(ctx.destination);

        await new Promise((resolve) => {
          source.onended = resolve;
          source.start(0);
        });
      } catch (err) {
        vlog('Audio playback error:', err);
      }
    }
    isPlayingRef.current = false;
  };

  // Refs for ScriptProcessor PCM capture
  const scriptNodeRef = useRef(null);
  const sourceNodeRef = useRef(null);

  // Convert float32 samples to int16 PCM bytes
  const float32ToInt16 = (float32Array) => {
    const int16 = new Int16Array(float32Array.length);
    for (let i = 0; i < float32Array.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Array[i]));
      int16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
    return int16.buffer;
  };

  // Downsample from source sample rate to 16kHz
  const downsampleTo16k = (buffer, sourceSampleRate) => {
    if (sourceSampleRate === 16000) return buffer;
    const ratio = sourceSampleRate / 16000;
    const newLength = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLength);
    for (let i = 0; i < newLength; i++) {
      const idx = Math.round(i * ratio);
      result[i] = buffer[Math.min(idx, buffer.length - 1)];
    }
    return result;
  };

  // Handle WebSocket voice connection
  useEffect(() => {
    if (!isLive) {
      // Send END signal before cleaning up (if WS is still open)
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        vlog('Sending END signal to backend...')
        wsRef.current.send("END");
        setVoiceStatus("processing");
        useStore.setState(state => { state.caption = "Processing your voice..." });
        // Give backend time to process before closing
        const ws = wsRef.current;
        setTimeout(() => {
          if (ws.readyState === WebSocket.OPEN) ws.close();
        }, 15000);
      }

      // Stop audio capture
      if (scriptNodeRef.current) {
        scriptNodeRef.current.disconnect();
        scriptNodeRef.current = null;
      }
      if (sourceNodeRef.current) {
        sourceNodeRef.current.disconnect();
        sourceNodeRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
        streamRef.current = null;
      }
      if (mediaRecorderRef.current) {
        mediaRecorderRef.current = null;
      }
      return;
    }

    const initVoice = async () => {
      vlog('Initializing voice agent via WebSocket...')
      setVoiceStatus("connecting")
      useStore.setState(state => { state.caption = "Connecting voice agent..." })

      try {
        // Request microphone access
        vlog('Requesting microphone access...')
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: { sampleRate: 16000, channelCount: 1, echoCancellation: true, noiseSuppression: true }
        });
        streamRef.current = stream;
        vlog('Microphone access granted')

        // Connect WebSocket to backend
        const wsUrl = BACKEND_URL.replace(/^http/, 'ws') + '/ws/voice';
        vlog(`Connecting WebSocket to ${wsUrl}...`)
        const ws = new WebSocket(wsUrl);
        wsRef.current = ws;

        ws.binaryType = 'arraybuffer';

        ws.onopen = () => {
          vlog('WebSocket connected! Starting raw PCM audio capture...')
          setVoiceStatus("listening")
          useStore.setState(state => {
            state.caption = "Voice agent ready! Speak, then click mic again to send."
            state.voiceConnected = true
          })

          // Use ScriptProcessorNode to capture raw PCM (not MediaRecorder which encodes to webm)
          if (!audioContextRef.current || audioContextRef.current.state === 'closed') {
            audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)({
              sampleRate: 16000
            });
          }
          const ctx = audioContextRef.current;
          if (ctx.state === 'suspended') ctx.resume();

          const source = ctx.createMediaStreamSource(stream);
          sourceNodeRef.current = source;

          // ScriptProcessorNode: buffer size 4096, 1 input channel, 1 output channel
          const scriptNode = ctx.createScriptProcessor(4096, 1, 1);
          scriptNodeRef.current = scriptNode;

          scriptNode.onaudioprocess = (e) => {
            if (ws.readyState !== WebSocket.OPEN) return;
            const inputData = e.inputBuffer.getChannelData(0);
            // Downsample if needed and convert to int16 PCM
            const downsampled = downsampleTo16k(inputData, ctx.sampleRate);
            const pcmBytes = float32ToInt16(downsampled);
            ws.send(pcmBytes);
          };

          source.connect(scriptNode);
          // Connect to destination to keep the pipeline active (silent output)
          scriptNode.connect(ctx.destination);
          vlog(`Audio capture active - streaming raw PCM at ${ctx.sampleRate}Hz`)
        };

        ws.onmessage = (event) => {
          if (event.data instanceof ArrayBuffer) {
            // Binary data = TTS audio response
            vlog(`Received TTS audio: ${event.data.byteLength} bytes`)
            audioQueueRef.current.push(event.data);
            playNextAudio();
          } else {
            // Text data = JSON command
            try {
              const msg = JSON.parse(event.data);
              vlog('Received command:', msg)

              switch (msg.type) {
                case 'highlight':
                  useStore.setState(state => {
                    state.highlightNodes = msg.imageIds
                    state.resetCam = true
                  });
                  break;

                case 'layout':
                  setLayout(msg.layout);
                  break;

                case 'music':
                  if (msg.mood) {
                    setMusicMood(msg.mood);
                  } else {
                    stopMusic();
                  }
                  break;

                case 'response':
                  vlog('Assistant response:', msg.text)
                  useStore.setState(state => {
                    state.caption = msg.text
                  });
                  setVoiceStatus("listening");
                  break;

                case 'transcript':
                  vlog('User said:', msg.text)
                  useStore.setState(state => {
                    state.caption = `You: "${msg.text}"`
                  });
                  setVoiceStatus("processing");
                  break;

                case 'error':
                  vlog('Backend error:', msg.message)
                  useStore.setState(state => {
                    state.caption = `Error: ${msg.message}`
                  });
                  break;

                default:
                  vlog('Unknown command type:', msg.type)
              }
            } catch (err) {
              vlog('Failed to parse WebSocket message:', err)
            }
          }
        };

        ws.onerror = (err) => {
          vlog('WebSocket error:', err)
          useStore.setState(state => {
            state.caption = "Voice connection error. Please try again."
          })
          setIsLive(false);
        };

        ws.onclose = (event) => {
          vlog(`WebSocket closed: code=${event.code} reason=${event.reason}`)
          useStore.setState(state => {
            state.caption = "Voice agent disconnected."
            state.voiceConnected = false
          })
          setVoiceStatus("")
          wsRef.current = null;
          // Don't auto-setIsLive(false) here to avoid re-triggering cleanup
        };

      } catch (err) {
        vlog('FATAL ERROR during voice init:', err)
        console.error('[VOICE] Init error:', err)
        useStore.setState(state => {
          state.caption = `Voice agent failed: ${err?.message || 'Unknown error'}`
        })
        setVoiceStatus("")
        setIsLive(false)
      }
    };

    initVoice();
  }, [isLive]);

  // Combined status for caption display
  const tourCaption = isTourActive && tourNodesRef.current.length > 0
    ? `Touring ${tourCurrent + 1} / ${tourNodesRef.current.length}`
    : null;
  const displayCaption = tourCaption || caption || (
    voiceStatus === "connecting" ? "Connecting voice agent..." :
    voiceStatus === "listening" ? "Listening... speak now" :
    voiceStatus === "processing" ? "Processing your request..." :
    null
  );

  return (
    <main>
      {!images && (
        <div className="loading-overlay">
          <div className="loading-spinner" />
          <p className="loading-text">Loading your photos...</p>
        </div>
      )}
      <PhotoViz />
      <Sidebar />
      {gestureControl && <HandGestures />}

      {/* Top-left: layout & x-ray controls */}
      <div className="top-left-controls">
        <button
          onClick={() => setLayout("sphere")}
          className={c("layout-btn", { active: layout === "sphere" })}
        >
          <span className="icon">public</span>
          <span>Sphere</span>
        </button>
        <button
          onClick={() => setLayout("filmstrip")}
          className={c("layout-btn", { active: layout === "filmstrip" })}
        >
          <span className="icon">theaters</span>
          <span>Filmstrip</span>
        </button>
        <button
          onClick={() => setLayout("helix")}
          className={c("layout-btn", { active: layout === "helix" })}
        >
          <span className="icon">swipe_down</span>
          <span>Spiral</span>
        </button>
        <button
          onClick={() => setLayout("cascade")}
          className={c("layout-btn", { active: layout === "cascade" })}
        >
          <span className="icon">straighten</span>
          <span>Cascade</span>
        </button>
        <button
          onClick={() => setLayout("wave")}
          className={c("layout-btn", { active: layout === "wave" })}
        >
          <span className="icon">waves</span>
          <span>Wave</span>
        </button>
        <button
          onClick={() => setLayout("ribbon")}
          className={c("layout-btn", { active: layout === "ribbon" })}
        >
          <span className="icon">view_day</span>
          <span>Ribbon</span>
        </button>
        <button
          onClick={() => setLayout("reel")}
          className={c("layout-btn", { active: layout === "reel" })}
        >
          <span className="icon">movie</span>
          <span>Reel</span>
        </button>
        <button
          onClick={() => setLayout("vortex")}
          className={c("layout-btn", { active: layout === "vortex" })}
        >
          <span className="icon">motion_photos_on</span>
          <span>Vortex</span>
        </button>
        <button
          onClick={() => setLayout("ellipse")}
          className={c("layout-btn", { active: layout === "ellipse" })}
        >
          <span className="icon">filter_drama</span>
          <span>Ellipse</span>
        </button>
        <button
          onClick={() => setLayout("tunnel")}
          className={c("layout-btn", { active: layout === "tunnel" })}
        >
          <span className="icon">filter_drama</span>
          <span>Tunnel</span>
        </button>
        <button
          onClick={() => setXRayMode(!xRayMode)}
          className={c("layout-btn", { active: xRayMode })}
        >
          <span className="icon">visibility</span>
          <span>X-Ray</span>
        </button>
        <button
          onClick={() => {
            if (isTourActive) stopTour();
            resetView();
            setValue("");
          }}
          className="layout-btn reset-btn"
          title="Reset to initial state"
        >
          <span className="icon">restart_alt</span>
          <span>Reset</span>
        </button>
      </div>

      {/* Bottom-right: search + mic + sidebar */}
      <div className="bottom-right-panel">
        {displayCaption ? (
          <div className="caption">
            {showSpinner && <span className="caption-spinner" />}
            {displayCaption}
          </div>
        ) : null}
        <div className="search-row">
          <div className="search-bar">
            <span className="icon search-icon">search</span>
            <input
              value={value}
              onChange={(e) => setValue(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && value) {
                  sendQuery(value);
                  inputRef.current.blur();
                }
              }}
              ref={inputRef}
              placeholder={`Search\u2026 \u201C${searchPresets[searchPresetIdx]}\u201D`}
            />
            <img
              src="https://storage.googleapis.com/experiments-uploads/g2demos/photo-applet/spinner.svg"
              className={c("spinner", { active: showSpinner })}
            />
            <button
              onClick={() => {
                clearQuery();
                setValue("");
              }}
              className={c("clearButton", { active: highlightNodes })}
            >
              ×
            </button>
          </div>
          {highlightNodes && highlightNodes.length > 0 && (
            <button
              className={c("mic-button tour-btn", { active: isTourActive })}
              onClick={toggleTour}
              title={isTourActive ? "Stop tour" : "Auto-tour through results"}
            >
              <span className="icon">{isTourActive ? "stop" : "slideshow"}</span>
            </button>
          )}
          <button
            className={c("mic-button", { active: gestureControl })}
            onClick={() => useStore.setState(s => { s.gestureControl = !s.gestureControl })}
            title={gestureControl ? "Disable hand gestures" : "Enable hand gestures"}
          >
            <span className="icon">front_hand</span>
          </button>
          <button
            className={c("mic-button", { active: isLive })}
            onClick={() => setIsLive(!isLive)}
            title={isLive ? "Click to send voice & stop" : "Click to start voice"}
          >
            <span className="icon">{isLive ? "stop" : "mic"}</span>
          </button>
          <button
            onClick={toggleSidebar}
            className={c("sidebar-btn", { active: isSidebarOpen })}
            aria-label="Toggle photo list"
            title="Toggle photo list"
          >
            <span className="icon">list</span>
          </button>
        </div>
      </div>
    </main>
  );
}
