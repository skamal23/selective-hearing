import { ChevronLeft } from 'lucide-react'

import { AppChrome } from './AppChrome'

interface ProjectLoadingScreenProps {
  title: string
  onCancel: () => void
}

export function ProjectLoadingScreen({ title, onCancel }: ProjectLoadingScreenProps) {
  return (
    <main className="project-loading-screen" aria-label={`Loading ${title}`} aria-live="polite">
      <AppChrome onHome={onCancel} />
      <div className="player-toolbar">
        <button className="back-button" type="button" onClick={onCancel}>
          <ChevronLeft size={16} /> Library
        </button>
        <span className="loading-project-title">Opening {title}</span>
      </div>
      <div className="loading-workspace" aria-hidden="true">
        <aside className="loading-voice-rail">
          <span className="skeleton-line skeleton-label" />
          {Array.from({ length: 4 }, (_, index) => (
            <div className="skeleton-voice" key={index}>
              <span className="skeleton-circle" />
              <span className="skeleton-line" />
            </div>
          ))}
        </aside>
        <section className="loading-media-column">
          <div className="skeleton-video">
            <span className="skeleton-control-island" />
          </div>
          <div className="skeleton-timeline">
            {Array.from({ length: 4 }, (_, index) => (
              <span key={index} />
            ))}
          </div>
        </section>
      </div>
    </main>
  )
}
