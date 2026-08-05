import { AnimatePresence, motion } from 'motion/react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { isTauri } from '@tauri-apps/api/core'

import './App.css'
import { HomeScreen } from './components/HomeScreen'
import { PlayerScreen } from './components/PlayerScreen'
import { ProcessingScreen } from './components/ProcessingScreen'
import { ProjectLoadingScreen } from './components/ProjectLoadingScreen'
import { type Backend, tauriBackend } from './lib/backend'
import { previewBackend, previewProject, previewVideo } from './lib/preview'
import type {
  PreparedProject,
  ProcessingProgress,
  RecentProject,
  Speaker,
  TranscriptFormat,
  TranscriptState,
  VideoProbe,
} from './lib/types'

type Screen = 'home' | 'processing' | 'opening' | 'player'

interface AppProps {
  backend?: Backend
}

function App({ backend = tauriBackend }: AppProps) {
  const resolvedBackend = backend === tauriBackend && !isTauri() ? previewBackend : backend
  const previewScreen = !isTauri() ? new URLSearchParams(window.location.search).get('screen') : null
  const [screen, setScreen] = useState<Screen>(previewScreen === 'player' ? 'player' : previewScreen === 'processing' ? 'processing' : previewScreen === 'opening' ? 'opening' : 'home')
  const [recentProjects, setRecentProjects] = useState<RecentProject[]>([])
  const [selectedVideo, setSelectedVideo] = useState<VideoProbe | null>(previewScreen === 'processing' ? previewVideo : null)
  const [project, setProject] = useState<PreparedProject | null>(previewScreen === 'player' ? previewProject : null)
  const [progress, setProgress] = useState<ProcessingProgress>({
    value: 0,
    message: 'Starting the local processing engine',
  })
  const [toast, setToast] = useState<string | null>(null)
  const [openingManifestPath, setOpeningManifestPath] = useState<string | null>(null)
  const [openingProjectTitle, setOpeningProjectTitle] = useState('Conversation')
  const projectCache = useRef(new Map<string, Promise<PreparedProject>>())
  const openRequest = useRef(0)

  const updateTranscript = useCallback((manifestPath: string, transcript: TranscriptState) => {
    setProject((current) => (
      current?.manifestPath === manifestPath
        ? { ...current, transcript }
        : current
    ))
  }, [])

  const loadProjectCached = useCallback((manifestPath: string) => {
    const cached = projectCache.current.get(manifestPath)
    if (cached) return cached
    const pending = resolvedBackend.loadProject(manifestPath).catch((error) => {
      if (projectCache.current.get(manifestPath) === pending) {
        projectCache.current.delete(manifestPath)
      }
      throw error
    })
    projectCache.current.set(manifestPath, pending)
    return pending
  }, [resolvedBackend])

  const refreshRecent = useCallback(async () => {
    try {
      setRecentProjects(await resolvedBackend.listRecentProjects())
    } catch (error) {
      setToast(String(error))
    }
  }, [resolvedBackend])

  const selectVideo = useCallback(async (path: string) => {
    try {
      setSelectedVideo(await resolvedBackend.probeVideo(path))
      setToast(null)
    } catch (error) {
      setToast(String(error))
    }
  }, [resolvedBackend])

  useEffect(() => {
    void refreshRecent()
    const subscriptions = [
      resolvedBackend.onProgress(setProgress),
      resolvedBackend.onComplete((prepared) => {
        setProject(prepared)
        setScreen('player')
        setSelectedVideo(null)
        void refreshRecent()
      }),
      resolvedBackend.onError((message) => {
        setToast(message)
        setScreen('home')
      }),
      resolvedBackend.onTranscriptProgress((event) => {
        updateTranscript(event.manifestPath, {
          status: 'preparing',
          value: event.value,
          message: event.message,
        })
      }),
      resolvedBackend.onTranscriptReady((event) => {
        updateTranscript(event.manifestPath, {
          status: 'ready',
          document: event.document,
        })
      }),
      resolvedBackend.onTranscriptError((event) => {
        updateTranscript(event.manifestPath, {
          status: 'error',
          message: event.message,
        })
      }),
      resolvedBackend.onFileDrop((path) => void selectVideo(path)),
    ]
    return () => {
      void Promise.all(subscriptions).then((unlisteners) => {
        unlisteners.forEach((unlisten) => unlisten())
      })
    }
  }, [resolvedBackend, refreshRecent, selectVideo, updateTranscript])

  useEffect(() => {
    if (screen !== 'player' || !project || project.transcript.status !== 'missing') return
    const manifestPath = project.manifestPath
    updateTranscript(manifestPath, {
      status: 'preparing',
      value: null,
      message: 'Preparing private transcription',
    })
    void resolvedBackend.startTranscription(manifestPath).catch((error) => {
      updateTranscript(manifestPath, {
        status: 'error',
        message: String(error),
      })
    })
  }, [project, resolvedBackend, screen, updateTranscript])

  useEffect(() => {
    let cancelled = false
    const warmRecentProjects = async () => {
      for (const recent of recentProjects.slice(0, 4)) {
        if (cancelled) return
        try {
          await loadProjectCached(recent.manifestPath)
        } catch {
          // Opening the card surfaces the error and refreshes stale entries.
        }
      }
    }
    void warmRecentProjects()
    return () => { cancelled = true }
  }, [loadProjectCached, recentProjects])

  const chooseVideo = async () => {
    const path = await resolvedBackend.chooseVideo()
    if (path) await selectVideo(path)
  }

  const openRecent = async (manifestPath: string) => {
    const requestId = openRequest.current + 1
    openRequest.current = requestId
    setOpeningManifestPath(manifestPath)
    setOpeningProjectTitle(
      recentProjects.find((recent) => recent.manifestPath === manifestPath)?.title ?? 'Conversation',
    )
    setScreen('opening')
    try {
      const loaded = await loadProjectCached(manifestPath)
      if (openRequest.current !== requestId) return
      setProject(loaded)
      setScreen('player')
      setToast(null)
    } catch (error) {
      if (openRequest.current !== requestId) return
      setToast(String(error))
      setScreen('home')
      await refreshRecent()
    } finally {
      if (openRequest.current === requestId) setOpeningManifestPath(null)
    }
  }

  const cancelOpening = () => {
    openRequest.current += 1
    setOpeningManifestPath(null)
    setScreen('home')
  }

  const startProcessing = async () => {
    if (!selectedVideo) return
    setProgress({ value: 0, message: 'Starting the local processing engine' })
    setScreen('processing')
    try {
      await resolvedBackend.startProcessing(selectedVideo.path)
    } catch (error) {
      setToast(String(error))
      setScreen('home')
    }
  }

  const cancelProcessing = async () => {
    await resolvedBackend.cancelProcessing()
    setScreen('home')
    setToast('Preparation cancelled')
  }

  const exportAudio = async (speaker: Speaker) => {
    if (!project) return
    try {
      const path = await resolvedBackend.exportAudio(project, speaker.trackId, speaker.label)
      if (path) setToast(`Saved ${path.split('/').pop()}`)
    } catch (error) {
      setToast(String(error))
    }
  }

  const exportVideo = async (speaker: Speaker) => {
    if (!project) return
    try {
      const path = await resolvedBackend.exportVideo(project, speaker.trackId, speaker.label)
      if (path) setToast(`Saved ${path.split('/').pop()}`)
    } catch (error) {
      setToast(String(error))
    }
  }

  const exportTranscript = async (
    format: TranscriptFormat,
    speaker: Speaker | null,
  ) => {
    if (!project) return
    try {
      const label = speaker?.label ?? 'Conversation'
      const path = await resolvedBackend.exportTranscript(
        project,
        format,
        speaker?.speakerId ?? null,
        label,
      )
      if (path) setToast(`Saved ${path.split('/').pop()}`)
    } catch (error) {
      setToast(String(error))
    }
  }

  const retryTranscript = () => {
    if (!project) return
    updateTranscript(project.manifestPath, { status: 'missing' })
  }

  return (
    <div className="app-root">
      <AnimatePresence mode="wait" initial={false}>
        {screen === 'home' && (
          <motion.div className="screen-layer" key="home" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <HomeScreen
              recentProjects={recentProjects}
              selectedVideo={selectedVideo}
              onChooseVideo={() => void chooseVideo()}
              onOpenRecent={(path) => void openRecent(path)}
              onPrepare={() => void startProcessing()}
              mediaUrl={resolvedBackend.mediaUrl}
              openingManifestPath={openingManifestPath}
            />
          </motion.div>
        )}
        {screen === 'processing' && selectedVideo && (
          <motion.div className="screen-layer" key="processing" initial={{ opacity: 0, scale: 0.99 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }}>
            <ProcessingScreen video={selectedVideo} progress={progress} onCancel={() => void cancelProcessing()} />
          </motion.div>
        )}
        {screen === 'opening' && (
          <motion.div className="screen-layer" key="opening" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.14 }}>
            <ProjectLoadingScreen title={openingProjectTitle} onCancel={cancelOpening} />
          </motion.div>
        )}
        {screen === 'player' && project && (
          <motion.div className="screen-layer" key="player" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <PlayerScreen
              project={project}
              mediaUrl={resolvedBackend.mediaUrl}
              onBack={() => { setScreen('home'); void refreshRecent() }}
              onExportAudio={exportAudio}
              onExportVideo={exportVideo}
              onExportTranscript={(format, speaker) => void exportTranscript(format, speaker)}
              onRetryTranscript={retryTranscript}
              onSegmentPerson={resolvedBackend.segmentPerson}
            />
          </motion.div>
        )}
      </AnimatePresence>
      <AnimatePresence>
        {toast && (
          <motion.button
            className="toast"
            type="button"
            onClick={() => setToast(null)}
            initial={{ opacity: 0, y: 16, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8 }}
          >
            {toast}
          </motion.button>
        )}
      </AnimatePresence>
    </div>
  )
}

export default App
