import { FileVideo2, LoaderCircle, Play, Plus, Upload } from 'lucide-react'
import { motion } from 'motion/react'

import type { RecentProject, VideoProbe } from '../lib/types'
import { formatTime } from '../lib/player'
import { AppChrome } from './AppChrome'
import { ShaderBackground } from './ShaderBackground'

interface HomeScreenProps {
  recentProjects: RecentProject[]
  selectedVideo: VideoProbe | null
  onChooseVideo: () => void
  onOpenRecent: (manifestPath: string) => void
  onPrepare: () => void
  mediaUrl: (path: string | null) => string
  openingManifestPath?: string | null
}

export function HomeScreen({
  recentProjects,
  selectedVideo,
  onChooseVideo,
  onOpenRecent,
  onPrepare,
  mediaUrl,
  openingManifestPath = null,
}: HomeScreenProps) {
  return (
    <main className="home-screen">
      <div className="home-shader-background" aria-hidden="true">
        <ShaderBackground className="home-shader-canvas" />
      </div>
      <AppChrome />
      <section className="home-content">
        <motion.div
          className="home-heading"
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
        >
          <h1>Hear one voice.</h1>
          <p>Drop in a conversation, then click the person you want to listen to.</p>
        </motion.div>

        <motion.section
          className={`upload-surface ${selectedVideo ? 'has-video' : ''}`}
          data-glow
          initial={{ opacity: 0, scale: 0.985 }}
          animate={{ opacity: 1, scale: 1 }}
          transition={{ delay: 0.08, duration: 0.42 }}
        >
          <div className="upload-icon"><Upload size={23} /></div>
          {selectedVideo ? (
            <>
              <div className="selected-file">
                <FileVideo2 size={20} />
                <div>
                  <strong>{selectedVideo.path.split('/').pop()}</strong>
                  <span>{formatTime(selectedVideo.durationSeconds)} · {selectedVideo.width}×{selectedVideo.height}</span>
                </div>
              </div>
              <div className="upload-actions">
                <button className="button-secondary" type="button" onClick={onChooseVideo}>Change</button>
                <button className="button-colorful" type="button" onClick={onPrepare}>
                  <Play size={16} fill="currentColor" />
                  Prepare video
                </button>
              </div>
            </>
          ) : (
            <>
              <h2>Drop a conversation here</h2>
              <p>MP4, MOV, M4V, AVI, MKV, or WebM</p>
              <button className="button-colorful" type="button" onClick={onChooseVideo}>
                <Plus size={17} />
                Choose a video
              </button>
            </>
          )}
        </motion.section>

        {recentProjects.length > 0 && (
          <section className="recent-section" aria-labelledby="recent-title">
            <div className="section-heading">
              <h2 id="recent-title">Recent conversations</h2>
              <span>{recentProjects.length} ready</span>
            </div>
            <div className="recent-grid">
              {recentProjects.slice(0, 4).map((project, index) => (
                <motion.button
                  type="button"
                  className="recent-card"
                  key={project.manifestPath}
                  onClick={() => onOpenRecent(project.manifestPath)}
                  disabled={openingManifestPath === project.manifestPath}
                  aria-busy={openingManifestPath === project.manifestPath}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.14 + index * 0.04 }}
                >
                  <span className="recent-thumb">
                    {project.thumbnailPath ? (
                      <img src={mediaUrl(project.thumbnailPath)} alt="" />
                    ) : (
                      <FileVideo2 size={22} />
                    )}
                    <span className="recent-play">
                      {openingManifestPath === project.manifestPath
                        ? <LoaderCircle className="spin" size={14} />
                        : <Play size={13} fill="currentColor" />}
                    </span>
                  </span>
                  <span className="recent-copy">
                    <strong>{project.title}</strong>
                    <span>{formatTime(project.durationSeconds)} · {project.voiceCount} voices</span>
                  </span>
                </motion.button>
              ))}
            </div>
          </section>
        )}
      </section>
    </main>
  )
}
