import {
  Braces,
  Captions,
  ChevronDown,
  ChevronUp,
  Download,
  FileText,
  RefreshCw,
  Search,
  X,
} from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { formatTime } from '../lib/player'
import type {
  Speaker,
  TranscriptCue,
  TranscriptFormat,
  TranscriptState,
} from '../lib/types'

interface TranscriptPanelProps {
  transcript: TranscriptState
  speakers: Speaker[]
  currentTime: number
  focusedSpeakerId: string | null
  mediaUrl: (path: string | null) => string
  onClose: () => void
  onSeek: (seconds: number) => void
  onRetry: () => void
  onExport: (format: TranscriptFormat, speaker: Speaker | null) => void
}

function cueIsActive(cue: TranscriptCue, currentTime: number): boolean {
  return currentTime >= cue.startSeconds && currentTime <= cue.endSeconds + 0.12
}

export function TranscriptPanel({
  transcript,
  speakers,
  currentTime,
  focusedSpeakerId,
  mediaUrl,
  onClose,
  onSeek,
  onRetry,
  onExport,
}: TranscriptPanelProps) {
  const [showAll, setShowAll] = useState(focusedSpeakerId === null)
  const [query, setQuery] = useState('')
  const [following, setFollowing] = useState(true)
  const [exportOpen, setExportOpen] = useState(false)
  const cueRefs = useRef(new Map<string, HTMLButtonElement>())
  const cueListRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    setShowAll(focusedSpeakerId === null)
    setFollowing(true)
  }, [focusedSpeakerId])

  const focusedSpeaker = speakers.find(
    (speaker) => speaker.speakerId === focusedSpeakerId,
  ) ?? null
  const document = transcript.status === 'ready' ? transcript.document : null
  const filteredCues = useMemo(() => {
    if (!document) return []
    const normalizedQuery = query.trim().toLocaleLowerCase()
    return document.cues.filter((cue) => (
      (showAll || cue.speakerId === focusedSpeakerId)
      && (!normalizedQuery || cue.text.toLocaleLowerCase().includes(normalizedQuery))
    ))
  }, [document, focusedSpeakerId, query, showAll])
  const activeCue = document?.cues.find((cue) => cueIsActive(cue, currentTime)) ?? null

  useEffect(() => {
    if (!following || !activeCue || query) return
    const cue = cueRefs.current.get(activeCue.cueId)
    const cueList = cueListRef.current
    if (!cue || !cueList) return
    const top = Math.max(
      0,
      cue.offsetTop - (cueList.clientHeight - cue.offsetHeight) / 2,
    )
    cueList.scrollTo({
      top,
      behavior: 'smooth',
    })
  }, [activeCue, following, query])

  const seekAdjacent = (direction: -1 | 1) => {
    if (!filteredCues.length) return
    const activeIndex = filteredCues.findIndex((cue) => cue.cueId === activeCue?.cueId)
    const insertionIndex = filteredCues.findIndex((cue) => cue.startSeconds > currentTime)
    const base = activeIndex >= 0
      ? activeIndex
      : direction > 0
        ? (insertionIndex >= 0 ? insertionIndex - 1 : filteredCues.length - 1)
        : (insertionIndex >= 0 ? insertionIndex : filteredCues.length)
    const next = filteredCues[Math.max(0, Math.min(filteredCues.length - 1, base + direction))]
    if (next) {
      setFollowing(true)
      onSeek(next.startSeconds)
    }
  }

  const exportScope = showAll ? null : focusedSpeaker
  const exportWith = (format: TranscriptFormat) => {
    setExportOpen(false)
    onExport(format, exportScope)
  }

  return (
    <motion.aside
      className="transcript-panel"
      aria-label="Transcript"
      initial={{ opacity: 0, x: 18 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 12 }}
      transition={{ duration: 0.2, ease: [0.23, 1, 0.32, 1] }}
    >
      <header className="transcript-header">
        <div>
          <h2>Transcript</h2>
          <p>Private and processed on this Mac</p>
        </div>
        <button className="icon-button" type="button" onClick={onClose} aria-label="Close transcript">
          <X size={17} />
        </button>
      </header>

      {transcript.status === 'preparing' && (
        <div className="transcript-state">
          <span className="transcript-loader" />
          <strong>{transcript.message}</strong>
          <p>The video is ready while this finishes.</p>
          <div className={`transcript-progress ${transcript.value === null ? 'indeterminate' : ''}`}>
            <span style={{ width: `${Math.max(7, (transcript.value ?? 0.18) * 100)}%` }} />
          </div>
          <small>The first transcript downloads the local model once.</small>
        </div>
      )}

      {transcript.status === 'missing' && (
        <div className="transcript-state">
          <FileText size={22} />
          <strong>Transcript has not started</strong>
          <p>Playback stays available while it is created locally.</p>
          <button className="button-secondary" type="button" onClick={onRetry}>
            <RefreshCw size={14} /> Start transcription
          </button>
        </div>
      )}

      {transcript.status === 'error' && (
        <div className="transcript-state error">
          <FileText size={22} />
          <strong>Transcript unavailable</strong>
          <p>{transcript.message}</p>
          <button
            className="button-secondary"
            type="button"
            onClick={onRetry}
            aria-label="Try transcription again"
          >
            <RefreshCw size={14} /> Try again
          </button>
        </div>
      )}

      {document && (
        <>
          <div className="transcript-tools">
            <div className="transcript-scope" aria-label="Transcript scope">
              <button
                type="button"
                className={showAll ? 'active' : ''}
                onClick={() => setShowAll(true)}
                aria-label="Entire conversation"
              >
                Conversation
              </button>
              {focusedSpeaker && (
                <button
                  type="button"
                  className={!showAll ? 'active' : ''}
                  onClick={() => setShowAll(false)}
                  aria-label={`${focusedSpeaker.label} only`}
                >
                  {focusedSpeaker.label}
                </button>
              )}
            </div>

            <div className="transcript-action-row">
              <label className="transcript-search">
                <Search size={14} />
                <input
                  type="search"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="Search"
                  aria-label="Search transcript"
                />
              </label>
              <button
                className="icon-button"
                type="button"
                onClick={() => seekAdjacent(-1)}
                aria-label="Previous transcript moment"
                title="Previous moment"
              >
                <ChevronUp size={15} />
              </button>
              <button
                className="icon-button"
                type="button"
                onClick={() => seekAdjacent(1)}
                aria-label="Next transcript moment"
                title="Next moment"
              >
                <ChevronDown size={15} />
              </button>
              <div className="transcript-export-wrap">
                <button
                  className="icon-button"
                  type="button"
                  onClick={() => setExportOpen((open) => !open)}
                  aria-label="Download transcript"
                >
                  <Download size={15} />
                </button>
                <AnimatePresence>
                  {exportOpen && (
                    <motion.div
                      className="transcript-export-menu"
                      initial={{ opacity: 0, y: 5, scale: 0.97 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      exit={{ opacity: 0, y: 4, scale: 0.98 }}
                      transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
                    >
                      <button type="button" onClick={() => exportWith('txt')} aria-label="Plain text">
                        <FileText size={14} /> Plain text
                      </button>
                      <button type="button" onClick={() => exportWith('vtt')} aria-label="WebVTT captions">
                        <Captions size={14} /> WebVTT captions
                      </button>
                      <button type="button" onClick={() => exportWith('json')} aria-label="Transcript JSON">
                        <Braces size={14} /> Transcript JSON
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>

            <div className="transcript-meta">
              <span>{filteredCues.length} moments</span>
              {!showAll && focusedSpeaker && <span>{focusedSpeaker.label}</span>}
            </div>
          </div>

          <div
            ref={cueListRef}
            className="transcript-cues"
            aria-label="Transcript cues"
            onWheel={() => setFollowing(false)}
            onPointerDown={() => setFollowing(false)}
          >
            {filteredCues.map((cue) => {
              const speaker = speakers.find((item) => item.speakerId === cue.speakerId) ?? null
              const active = cueIsActive(cue, currentTime)
              return (
                <button
                  className={`transcript-cue ${active ? 'active' : ''}`}
                  type="button"
                  key={cue.cueId}
                  ref={(element) => {
                    if (element) cueRefs.current.set(cue.cueId, element)
                    else cueRefs.current.delete(cue.cueId)
                  }}
                  onClick={() => {
                    setFollowing(true)
                    onSeek(cue.startSeconds)
                  }}
                >
                  <span className="transcript-cue-head">
                    <span className="transcript-mini-portrait">
                      {speaker?.thumbnailPath
                        ? <img src={mediaUrl(speaker.thumbnailPath)} alt="" />
                        : <FileText size={12} />}
                    </span>
                    <strong>{speaker?.label ?? 'Unknown speaker'}</strong>
                    <time>{formatTime(cue.startSeconds)}</time>
                  </span>
                  <span className="sr-only">{cue.text}</span>
                  <span className="transcript-cue-copy" aria-hidden="true">
                    {cue.wordIndices.map((wordIndex) => {
                      const word = document.words[wordIndex]
                      if (!word) return null
                      const wordActive = currentTime >= word.startSeconds && currentTime <= word.endSeconds
                      return (
                        <span
                          className={`transcript-word ${wordActive ? 'active' : ''}`}
                          key={`${cue.cueId}-${wordIndex}`}
                        >
                          {word.text}{' '}
                        </span>
                      )
                    })}
                  </span>
                </button>
              )
            })}
            {!filteredCues.length && (
              <div className="transcript-empty">
                <Search size={18} />
                <span>{query ? 'No matching dialogue' : 'No attributed dialogue'}</span>
              </div>
            )}
          </div>

          {!following && (
            <button
              className="resume-follow"
              type="button"
              onClick={() => setFollowing(true)}
              aria-label="Resume following playback"
            >
              Follow playback
            </button>
          )}
        </>
      )}
    </motion.aside>
  )
}
