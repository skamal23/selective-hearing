import {
  AudioLines,
  BookOpenText,
  ChevronDown,
  ChevronLeft,
  ChevronUp,
  Expand,
  Layers3,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Volume2,
  VolumeX,
} from 'lucide-react'
import { AnimatePresence, LayoutGroup, motion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import {
  displayedVideoRect,
  formatTime,
  isSpeaking,
  normalizedVideoPoint,
  speakerFaceCenterAtTime,
  speakerHitAtPoint,
  translatedMaskRect,
} from '../lib/player'
import { captureVideoFrame } from '../lib/frameCapture'
import type {
  PersonMaskRequest,
  PersonMaskResult,
  PreparedProject,
  Speaker,
  TranscriptFormat,
} from '../lib/types'
import type { PixelRect } from '../lib/player'
import { ActivityTimeline } from './ActivityTimeline'
import { AppChrome } from './AppChrome'
import {
  LIQUID_RIPPLE_LIFETIME_MS,
  PersonSelectionRipple,
  type RippleSelection,
} from './PersonSelectionRipple'
import { TranscriptPanel } from './TranscriptPanel'

const MAX_RIPPLE_RESPONSE_AGE_MS = 1100
const MAX_RIPPLE_VIDEO_DRIFT_SECONDS = 0.65

interface RippleState {
  selection: RippleSelection
  maskDataUrl: string | null
  maskRect: PixelRect | null
}

interface PlayerScreenProps {
  project: PreparedProject
  mediaUrl: (path: string | null) => string
  onBack: () => void
  onExportAudio: (speaker: Speaker) => Promise<void>
  onExportVideo: (speaker: Speaker) => Promise<void>
  onExportTranscript: (format: TranscriptFormat, speaker: Speaker | null) => void
  onRetryTranscript: () => void
  onSegmentPerson: (request: PersonMaskRequest) => Promise<PersonMaskResult | null>
  captureFrame?: (video: HTMLVideoElement) => Promise<string | null>
}

export function PlayerScreen({
  project,
  mediaUrl,
  onBack,
  onExportAudio,
  onExportVideo,
  onExportTranscript,
  onRetryTranscript,
  onSegmentPerson,
  captureFrame = captureVideoFrame,
}: PlayerScreenProps) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const audioRefs = useRef(new Map<string, HTMLAudioElement>())
  const videoSurfaceRef = useRef<HTMLDivElement>(null)
  const transcriptDrawerRef = useRef<HTMLElement>(null)
  const audioSwitchRef = useRef(0)
  const selectedTrackRef = useRef(project.tracks[0]?.trackId ?? '')
  const [selectedTrackId, setSelectedTrackId] = useState(project.tracks[0]?.trackId ?? '')
  const [currentTime, setCurrentTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [volume, setVolume] = useState(1)
  const [playbackRate, setPlaybackRate] = useState(1)
  const [clickable, setClickable] = useState(false)
  const [selectionPulse, setSelectionPulse] = useState(0)
  const [timelineOpen, setTimelineOpen] = useState(true)
  const [transcriptOpen, setTranscriptOpen] = useState(false)
  const [transcriptSpeakerId, setTranscriptSpeakerId] = useState<string | null>(null)
  const [ripple, setRipple] = useState<RippleState | null>(null)
  const rippleGenerationRef = useRef(0)
  const activeRippleRef = useRef(0)
  const clearRippleTimerRef = useRef<number | null>(null)

  const selectedTrack = useMemo(
    () => project.tracks.find((track) => track.trackId === selectedTrackId) ?? project.tracks[0],
    [project.tracks, selectedTrackId],
  )
  const selectedSpeaker = useMemo(
    () => project.speakers.find((speaker) => speaker.speakerId === selectedTrack?.speakerId) ?? null,
    [project.speakers, selectedTrack],
  )

  const activeAudio = () => audioRefs.current.get(selectedTrackRef.current) ?? null
  const pauseAllAudio = () => {
    for (const audio of audioRefs.current.values()) audio.pause()
  }

  useEffect(() => {
    for (const [trackId, audio] of audioRefs.current) {
      audio.volume = trackId === selectedTrackRef.current ? volume : 0
    }
  }, [volume])

  useEffect(() => {
    const interval = window.setInterval(() => {
      const video = videoRef.current
      if (!video || video.paused || video.seeking) return
      for (const audio of audioRefs.current.values()) {
        if (!audio.paused && !audio.seeking && Math.abs(video.currentTime - audio.currentTime) > 0.4) {
          audio.currentTime = video.currentTime
        }
      }
    }, 2000)
    return () => window.clearInterval(interval)
  }, [])

  useEffect(() => () => {
    if (clearRippleTimerRef.current !== null) window.clearTimeout(clearRippleTimerRef.current)
    activeRippleRef.current = 0
  }, [])

  useEffect(() => {
    if (!transcriptOpen) return
    transcriptDrawerRef.current?.scrollIntoView({
      behavior: 'smooth',
      block: 'nearest',
    })
  }, [transcriptOpen])

  const togglePlayback = async () => {
    const video = videoRef.current
    const audios = [...audioRefs.current.entries()]
    const selectedAudio = activeAudio()
    if (!video || !selectedAudio || audios.length === 0) return
    if (video.paused) {
      if (video.currentTime >= project.video.durationSeconds - 0.05) {
        video.currentTime = 0
      }
      for (const [trackId, audio] of audios) {
        audio.currentTime = video.currentTime
        audio.volume = trackId === selectedTrackRef.current ? volume : 0
      }
      const results = await Promise.allSettled([
        video.play(),
        ...audios.map(([, audio]) => audio.play()),
      ])
      const selectedIndex = audios.findIndex(([trackId]) => trackId === selectedTrackRef.current)
      const videoFailed = results[0].status === 'rejected'
      const selectedFailed = selectedIndex < 0 || results[selectedIndex + 1].status === 'rejected'
      if (videoFailed || selectedFailed) {
        video.pause()
        pauseAllAudio()
        console.error('Could not start playback')
      }
    } else {
      video.pause()
      pauseAllAudio()
    }
  }

  const seek = (seconds: number) => {
    const video = videoRef.current
    if (!video) return
    video.currentTime = Math.max(0, Math.min(seconds, project.video.durationSeconds))
    for (const audio of audioRefs.current.values()) audio.currentTime = video.currentTime
    setCurrentTime(video.currentTime)
  }

  const selectTrack = (trackId: string) => {
    const track = project.tracks.find((candidate) => candidate.trackId === trackId)
    if (!track) return
    if (track.trackId === selectedTrackRef.current) return
    const video = videoRef.current
    const previous = activeAudio()
    const next = audioRefs.current.get(track.trackId)
    if (!video || !next) return
    audioSwitchRef.current += 1
    selectedTrackRef.current = track.trackId
    setSelectedTrackId(track.trackId)
    setSelectionPulse((value) => value + 1)
    if (!next.paused || video.paused) {
      if (previous) previous.volume = 0
      next.volume = volume
      return
    }

    const switchId = audioSwitchRef.current
    next.currentTime = video.currentTime
    next.volume = 0
    const finishHandoff = () => {
      if (audioSwitchRef.current !== switchId) return
      if (previous) previous.volume = 0
      next.volume = volume
    }
    next.addEventListener('playing', finishHandoff, { once: true })
    void next.play().catch((error) => {
      if (audioSwitchRef.current === switchId) {
        selectedTrackRef.current = previous?.dataset.trackId ?? project.tracks[0]?.trackId ?? ''
        setSelectedTrackId(selectedTrackRef.current)
        if (previous) previous.volume = volume
      }
      console.error('Could not switch to the selected voice', error)
    })
  }

  const selectSpeaker = (speaker: Speaker) => selectTrack(speaker.trackId)
  const openTranscript = (speakerId: string | null) => {
    setTranscriptSpeakerId(speakerId)
    setTranscriptOpen(true)
  }

  const cyclePlaybackRate = () => {
    const rates = [1, 1.25, 1.5, 2]
    const next = rates[(rates.indexOf(playbackRate) + 1) % rates.length]
    setPlaybackRate(next)
    if (videoRef.current) videoRef.current.playbackRate = next
    for (const audio of audioRefs.current.values()) audio.playbackRate = next
  }

  const toggleMute = () => {
    const next = volume > 0 ? 0 : 1
    setVolume(next)
    const audio = activeAudio()
    if (audio) audio.volume = next
  }

  const speakerAtPointer = (event: React.PointerEvent<HTMLDivElement>) => {
    const surface = videoSurfaceRef.current
    if (!surface) return null
    const rect = surface.getBoundingClientRect()
    const contentWidth = surface.clientWidth || Math.max(0, rect.width - surface.clientLeft * 2)
    const contentHeight = surface.clientHeight || Math.max(0, rect.height - surface.clientTop * 2)
    return speakerHitAtPoint(
      project.speakers,
      videoRef.current?.currentTime ?? currentTime,
      event.clientX - rect.left - surface.clientLeft,
      event.clientY - rect.top - surface.clientTop,
      contentWidth,
      contentHeight,
      project.video.width,
      project.video.height,
      project.video.frameRate,
    )
  }

  const scheduleRippleClear = (generation: number, delay: number) => {
    if (clearRippleTimerRef.current !== null) window.clearTimeout(clearRippleTimerRef.current)
    clearRippleTimerRef.current = window.setTimeout(() => {
      if (activeRippleRef.current !== generation) return
      activeRippleRef.current = 0
      setRipple(null)
    }, delay)
  }

  const requestExactRipple = async (selection: RippleSelection) => {
    const video = videoRef.current
    if (!video || activeRippleRef.current !== selection.generation) return
    try {
      const frameBase64 = await captureFrame(video)
      if (!frameBase64 || activeRippleRef.current !== selection.generation) {
        scheduleRippleClear(selection.generation, 220)
        return
      }
      const result = await onSegmentPerson({
        requestId: selection.generation,
        frameBase64,
        faceX: selection.maskX,
        faceY: selection.maskY,
      })
      if (
        !result
        || result.requestId !== selection.generation
        || activeRippleRef.current !== selection.generation
      ) {
        scheduleRippleClear(selection.generation, 220)
        return
      }
      const surface = videoSurfaceRef.current
      const speaker = project.speakers.find(
        (candidate) => candidate.speakerId === selection.speakerId,
      )
      const latestTime = video.currentTime
      const currentFace = speaker
        ? speakerFaceCenterAtTime(speaker, latestTime, project.video.frameRate)
        : null
      if (
        !surface
        || !currentFace
        || Date.now() - selection.requestedAtMs > MAX_RIPPLE_RESPONSE_AGE_MS
        || Math.abs(latestTime - selection.timestamp) > MAX_RIPPLE_VIDEO_DRIFT_SECONDS
      ) {
        scheduleRippleClear(selection.generation, 220)
        return
      }
      const bounds = surface.getBoundingClientRect()
      const contentWidth = surface.clientWidth
        || Math.max(0, bounds.width - surface.clientLeft * 2)
      const contentHeight = surface.clientHeight
        || Math.max(0, bounds.height - surface.clientTop * 2)
      const currentVideoRect = displayedVideoRect(
        contentWidth,
        contentHeight,
        project.video.width,
        project.video.height,
      )
      const resolvedMaskRect = translatedMaskRect(
        currentVideoRect,
        { x: selection.faceX, y: selection.faceY },
        currentFace,
      )
      setRipple((current) => (
        current?.selection.generation === selection.generation
          ? {
              selection,
              maskDataUrl: `data:image/png;base64,${result.pngBase64}`,
              maskRect: resolvedMaskRect,
            }
          : current
      ))
      scheduleRippleClear(selection.generation, LIQUID_RIPPLE_LIFETIME_MS)
    } catch (error) {
      console.info('Could not render exact person feedback', error)
      scheduleRippleClear(selection.generation, 220)
    }
  }

  const handleVideoClick = (event: React.PointerEvent<HTMLDivElement>) => {
    const hit = speakerAtPointer(event)
    const speaker = project.speakers.find((candidate) => candidate.speakerId === hit?.speakerId)
    if (!hit || !speaker) return
    const surface = videoSurfaceRef.current
    if (!surface) return
    const rect = surface.getBoundingClientRect()
    const clickX = event.clientX - rect.left - surface.clientLeft
    const clickY = event.clientY - rect.top - surface.clientTop
    const maskPoint = normalizedVideoPoint(
      { x: clickX, y: clickY },
      hit.videoRect,
    )
    if (!maskPoint) return
    const generation = rippleGenerationRef.current + 1
    rippleGenerationRef.current = generation
    activeRippleRef.current = generation
    if (clearRippleTimerRef.current !== null) window.clearTimeout(clearRippleTimerRef.current)
    const selection: RippleSelection = {
      generation,
      speakerId: speaker.speakerId,
      timestamp: videoRef.current?.currentTime ?? currentTime,
      clickX,
      clickY,
      faceX: hit.normalizedFacePoint.x,
      faceY: hit.normalizedFacePoint.y,
      maskX: maskPoint.x,
      maskY: maskPoint.y,
      requestedAtMs: Date.now(),
      videoRect: hit.videoRect,
    }
    setRipple({ selection, maskDataUrl: null, maskRect: null })
    selectSpeaker(speaker)
    scheduleRippleClear(generation, 1200)
    void requestExactRipple(selection)
  }

  return (
    <main className="player-screen">
      <AppChrome onHome={onBack} />
      <div className="player-toolbar">
        <button className="back-button" type="button" onClick={onBack}>
          <ChevronLeft size={16} /> Library
        </button>
        <div className="listening-summary" key={selectionPulse}>
          <span className="summary-pulse" />
          {selectedSpeaker ? `Listening to ${selectedSpeaker.label}` : 'Original conversation'}
          {selectedSpeaker && isSpeaking(selectedSpeaker.activity, currentTime) && <small>Speaking now</small>}
        </div>
      </div>

      <div className={`player-workspace ${transcriptOpen ? 'transcript-visible' : ''}`}>
        <aside className="speaker-rail" aria-label="Voices">
          <div className="rail-header">
            <span>Voices</span>
            <span className="rail-header-actions">
              <small>{project.speakers.length}</small>
              <button
                className={`rail-transcript-button transcript-${project.transcript.status}`}
                type="button"
                onClick={() => openTranscript(null)}
                aria-label="Open conversation transcript"
                title="Conversation transcript"
              >
                <BookOpenText size={15} />
                {project.transcript.status === 'preparing' && <span className="transcript-status-dot" />}
              </button>
            </span>
          </div>
          <LayoutGroup>
            <button
              className={`speaker-choice original-choice ${selectedSpeaker === null ? 'selected' : ''}`}
              type="button"
              onClick={() => selectTrack(project.tracks[0]?.trackId ?? '')}
              aria-label="Listen to original audio"
            >
              <span className="portrait original-portrait"><Layers3 size={19} /></span>
              <span>Original</span>
            </button>
            {project.speakers.map((speaker) => {
              const selected = speaker.speakerId === selectedSpeaker?.speakerId
              const speaking = isSpeaking(speaker.activity, currentTime)
              return (
                <motion.div
                  layout
                  className="speaker-choice-wrap"
                  key={speaker.speakerId}
                >
                  <button
                    className={`speaker-choice ${selected ? 'selected' : ''}`}
                    type="button"
                    onClick={() => selectSpeaker(speaker)}
                    aria-label={`Listen to ${speaker.label}`}
                  >
                    <motion.span layout className="portrait">
                      {speaker.thumbnailPath ? <img src={mediaUrl(speaker.thumbnailPath)} alt="" /> : <AudioLines size={18} />}
                      {speaking && <span className="speaking-ring" />}
                    </motion.span>
                    <motion.span layout className="speaker-label">{speaker.label}</motion.span>
                    {selected && (
                      <motion.span className="listening-capsule" layoutId="listening-capsule">
                        <AudioLines size={14} /> Now listening
                      </motion.span>
                    )}
                  </button>
                  <button
                    className="speaker-transcript-button"
                    type="button"
                    onClick={() => openTranscript(speaker.speakerId)}
                    aria-label={`Open ${speaker.label} transcript`}
                    title={`${speaker.label} transcript`}
                  >
                    <BookOpenText size={14} />
                  </button>
                </motion.div>
              )
            })}
          </LayoutGroup>
        </aside>

        <section className="media-column">
          <div
            className={`video-shell ${clickable ? 'clickable-person' : ''}`}
            ref={videoSurfaceRef}
            style={{ aspectRatio: `${project.video.width} / ${project.video.height}` }}
            onPointerMove={(event) => setClickable(Boolean(speakerAtPointer(event)))}
            onPointerLeave={() => setClickable(false)}
            onPointerDown={handleVideoClick}
          >
            <video
              ref={videoRef}
              src={mediaUrl(project.sourceVideoPath)}
              crossOrigin="anonymous"
              muted
              playsInline
              preload="auto"
              onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
              onPlay={() => setPlaying(true)}
              onPause={() => {
                setPlaying(false)
                pauseAllAudio()
              }}
              onSeeking={(event) => {
                for (const audio of audioRefs.current.values()) {
                  audio.currentTime = event.currentTarget.currentTime
                }
              }}
              onEnded={() => {
                setPlaying(false)
                pauseAllAudio()
              }}
            />
            {ripple && (
              <PersonSelectionRipple
                selection={ripple.selection}
                maskDataUrl={ripple.maskDataUrl}
                maskRect={ripple.maskRect}
              />
            )}
            {project.tracks.map((track) => (
              <audio
                key={track.trackId}
                ref={(element) => {
                  if (element) audioRefs.current.set(track.trackId, element)
                  else audioRefs.current.delete(track.trackId)
                }}
                data-track-id={track.trackId}
                src={mediaUrl(track.path)}
                preload="auto"
              />
            ))}
            <div className="transport-bar" onPointerDown={(event) => event.stopPropagation()}>
              <div className="transport-progress-row">
                <span>{formatTime(currentTime)}</span>
                <input
                  className="video-progress"
                  type="range"
                  min="0"
                  max={project.video.durationSeconds}
                  step="0.05"
                  value={currentTime}
                  aria-label="Video position"
                  onChange={(event) => seek(Number(event.target.value))}
                />
                <span>{formatTime(project.video.durationSeconds)}</span>
              </div>
              <div className="transport-controls">
                <button className="transport-main" type="button" onClick={() => void togglePlayback()} aria-label={playing ? 'Pause' : 'Play'}>
                  {playing ? <Pause size={17} fill="currentColor" /> : <Play size={17} fill="currentColor" />}
                </button>
                <button className="icon-button" type="button" onClick={() => seek(currentTime - 10)} title="Back 10 seconds"><RotateCcw size={16} /></button>
                <button className="icon-button" type="button" onClick={() => seek(currentTime + 10)} title="Forward 10 seconds"><RotateCw size={16} /></button>
                <button className="icon-button" type="button" onClick={toggleMute} aria-label={volume > 0 ? 'Mute' : 'Unmute'}>
                  {volume > 0 ? <Volume2 size={16} /> : <VolumeX size={16} />}
                </button>
                <input
                  className="volume-slider"
                  type="range"
                  min="0"
                  max="1"
                  step="0.01"
                  value={volume}
                  aria-label="Volume"
                  onChange={(event) => {
                    const next = Number(event.target.value)
                    setVolume(next)
                    const audio = activeAudio()
                    if (audio) audio.volume = next
                  }}
                />
                <span className="transport-spacer" />
                <button
                  className="speed-button"
                  type="button"
                  onClick={cyclePlaybackRate}
                  aria-label={playbackRate === 1 ? 'Normal playback speed' : `${playbackRate} times playback speed`}
                >
                  {playbackRate}x
                </button>
                <button className="icon-button" type="button" onClick={() => videoSurfaceRef.current?.requestFullscreen()} title="Full screen"><Expand size={17} /></button>
              </div>
            </div>
          </div>

          <div className="player-drawers">
            <section className={`bottom-drawer timeline-drawer ${timelineOpen ? 'open' : ''}`}>
              <button
                className="drawer-toggle"
                type="button"
                onClick={() => setTimelineOpen((open) => !open)}
                aria-expanded={timelineOpen}
                aria-label={`${timelineOpen ? 'Collapse' : 'Expand'} speaker activity`}
              >
                <span><AudioLines size={15} /> Speaker activity</span>
                {timelineOpen ? <ChevronDown size={16} /> : <ChevronUp size={16} />}
              </button>
              <AnimatePresence initial={false}>
                {timelineOpen && (
                  <motion.div
                    className="drawer-content"
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
                  >
                    <ActivityTimeline
                      project={project}
                      currentTime={currentTime}
                      selectedSpeakerId={selectedSpeaker?.speakerId ?? null}
                      mediaUrl={mediaUrl}
                      onSeek={seek}
                      onSelectSpeaker={selectSpeaker}
                      onExportAudio={(speaker) => void onExportAudio(speaker)}
                      onExportVideo={(speaker) => void onExportVideo(speaker)}
                    />
                  </motion.div>
                )}
              </AnimatePresence>
            </section>

            <section
              ref={transcriptDrawerRef}
              className={`bottom-drawer transcript-drawer ${transcriptOpen ? 'open' : ''}`}
            >
              {transcriptOpen ? (
                <TranscriptPanel
                  transcript={project.transcript}
                  speakers={project.speakers}
                  currentTime={currentTime}
                  focusedSpeakerId={transcriptSpeakerId}
                  mediaUrl={mediaUrl}
                  onClose={() => setTranscriptOpen(false)}
                  onSeek={seek}
                  onRetry={onRetryTranscript}
                  onExport={onExportTranscript}
                />
              ) : (
                <button
                  className="drawer-toggle"
                  type="button"
                  onClick={() => openTranscript(null)}
                  aria-expanded="false"
                  aria-label="Expand transcript"
                >
                  <span><BookOpenText size={15} /> Transcript</span>
                  <ChevronUp size={16} />
                </button>
              )}
            </section>
          </div>
        </section>
      </div>
    </main>
  )
}
