import { Check, Circle, LoaderCircle, X } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'

import { stageForProgress } from '../lib/player'
import type { ProcessingProgress, VideoProbe } from '../lib/types'
import { AppChrome } from './AppChrome'
import { MetalBackground } from './MetalBackground'

const STAGES = [
  'Secure source',
  'Align audio',
  'Find persistent people',
  'Identify voices',
  'Match faces to voices',
  'Prepare listening tracks',
]

interface ProcessingScreenProps {
  video: VideoProbe
  progress: ProcessingProgress
  onCancel: () => void
}

export function ProcessingScreen({ video, progress, onCancel }: ProcessingScreenProps) {
  const active = stageForProgress(progress.value)
  return (
    <main className="processing-screen">
      <MetalBackground />
      <AppChrome />
      <section className="processing-panel">
        <div className="processing-orb" aria-hidden="true">
          <span /><span /><span />
        </div>
        <p className="eyebrow">Preparing {video.path.split('/').pop()}</p>
        <h1>Building your listening view</h1>
        <p className="processing-message">{progress.message}</p>
        <div className="progress-meta">
          <span>Overall progress</span>
          <strong>{Math.round(progress.value * 100)}%</strong>
        </div>
        <div className="progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress.value * 100)}>
          <motion.span
            animate={{ scaleX: Math.max(0.01, progress.value) }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
          />
        </div>
        <div className="stage-list">
          {STAGES.map((stage, index) => {
            const complete = index < active
            const current = index === active
            return (
              <motion.div className={`stage-row ${current ? 'current' : ''}`} key={stage} layout>
                <span className="stage-icon">
                  {complete ? <Check size={14} /> : current ? <LoaderCircle size={14} className="spin" /> : <Circle size={12} />}
                </span>
                <span>{stage}</span>
                <AnimatePresence>{current && <motion.small initial={{ opacity: 0 }} animate={{ opacity: 1 }}>In progress</motion.small>}</AnimatePresence>
              </motion.div>
            )
          })}
        </div>
        <button className="button-secondary cancel-button" type="button" onClick={onCancel}>
          <X size={15} /> Cancel
        </button>
      </section>
    </main>
  )
}
