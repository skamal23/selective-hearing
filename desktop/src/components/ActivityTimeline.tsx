import { AudioLines, Download, Film, Music2 } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useState } from 'react'

import { formatTime } from '../lib/player'
import type { PreparedProject, Speaker } from '../lib/types'

interface ActivityTimelineProps {
  project: PreparedProject
  currentTime: number
  selectedSpeakerId: string | null
  mediaUrl: (path: string | null) => string
  onSeek: (seconds: number) => void
  onSelectSpeaker: (speaker: Speaker) => void
  onExportAudio: (speaker: Speaker) => void
  onExportVideo: (speaker: Speaker) => void
}

const COLORS = ['lavender', 'cobalt', 'teal', 'coral']

export function ActivityTimeline({
  project,
  currentTime,
  selectedSpeakerId,
  mediaUrl,
  onSeek,
  onSelectSpeaker,
  onExportAudio,
  onExportVideo,
}: ActivityTimelineProps) {
  const [openExport, setOpenExport] = useState<string | null>(null)
  const duration = project.video.durationSeconds
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  const seekFromPointer = (event: React.MouseEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width))
    onSeek(ratio * duration)
  }

  return (
    <section
      className="activity-timeline"
      aria-label="Speaker activity timeline"
      style={{ height: `${Math.min(244, 52 + project.speakers.length * 40)}px` }}
    >
      <div className="timeline-ruler">
        <span className="timeline-label-spacer" />
        <div className="ruler-track">
          {ticks.map((tick) => (
            <span key={tick} style={{ left: `${tick * 100}%` }}>{formatTime(duration * tick)}</span>
          ))}
        </div>
        <span className="timeline-action-spacer" />
      </div>
      <div className="timeline-rows">
        <div className="timeline-playhead" style={{ left: `calc(66px + (100% - 118px) * ${currentTime / duration})` }}>
          <span />
        </div>
        {project.speakers.map((speaker, index) => {
          const selected = speaker.speakerId === selectedSpeakerId
          return (
            <div className={`timeline-row ${selected ? 'selected' : ''}`} key={speaker.speakerId}>
              <button
                className="timeline-portrait"
                type="button"
                onClick={() => onSelectSpeaker(speaker)}
                aria-label={`Listen to ${speaker.label}`}
              >
                {speaker.thumbnailPath ? <img src={mediaUrl(speaker.thumbnailPath)} alt="" /> : <AudioLines size={14} />}
              </button>
              <div className="speaker-lane" onClick={seekFromPointer}>
                <span className="lane-base" />
                {speaker.activity.map(([start, end], rangeIndex) => (
                  <motion.span
                    className={`activity-segment ${COLORS[index % COLORS.length]}`}
                    key={`${start}-${end}-${rangeIndex}`}
                    style={{
                      left: `${(start / duration) * 100}%`,
                      width: `${Math.max(((end - start) / duration) * 100, 0.18)}%`,
                    }}
                    initial={{ opacity: 0, scaleX: 0.75 }}
                    animate={{ opacity: selected ? 1 : 0.7, scaleX: 1 }}
                  />
                ))}
              </div>
              <div className="timeline-export-wrap">
                <button
                  className="icon-button timeline-export"
                  type="button"
                  title={`Export ${speaker.label}`}
                  aria-label={`Export ${speaker.label}`}
                  onClick={() => setOpenExport(openExport === speaker.speakerId ? null : speaker.speakerId)}
                >
                  <Download size={15} />
                </button>
                <AnimatePresence>
                  {openExport === speaker.speakerId && (
                    <motion.div
                      className="export-menu"
                      initial={{ opacity: 0, y: 5, scale: 0.97 }}
                      animate={{ opacity: 1, y: 0, scale: 1 }}
                      exit={{ opacity: 0, y: 4, scale: 0.98 }}
                    >
                      <button type="button" onClick={() => { setOpenExport(null); onExportAudio(speaker) }}>
                        <Music2 size={14} /> Audio (MP3)
                      </button>
                      <button type="button" onClick={() => { setOpenExport(null); onExportVideo(speaker) }}>
                        <Film size={14} /> Speaking clips (MP4)
                      </button>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
