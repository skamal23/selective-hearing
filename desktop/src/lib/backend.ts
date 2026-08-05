import { convertFileSrc, invoke, isTauri } from '@tauri-apps/api/core'
import { listen, type UnlistenFn } from '@tauri-apps/api/event'
import { getCurrentWebview } from '@tauri-apps/api/webview'
import { open, save } from '@tauri-apps/plugin-dialog'

import type {
  PreparedProject,
  PersonMaskRequest,
  PersonMaskResult,
  ProcessingProgress,
  RecentProject,
  TranscriptFailure,
  TranscriptFormat,
  TranscriptProgress,
  TranscriptReady,
  VideoProbe,
} from './types'

export interface Backend {
  chooseVideo(): Promise<string | null>
  probeVideo(path: string): Promise<VideoProbe>
  listRecentProjects(): Promise<RecentProject[]>
  loadProject(manifestPath: string): Promise<PreparedProject>
  startProcessing(videoPath: string): Promise<void>
  cancelProcessing(): Promise<void>
  onProgress(callback: (progress: ProcessingProgress) => void): Promise<UnlistenFn>
  onComplete(callback: (project: PreparedProject) => void): Promise<UnlistenFn>
  onError(callback: (message: string) => void): Promise<UnlistenFn>
  startTranscription(manifestPath: string): Promise<void>
  onTranscriptProgress(callback: (progress: TranscriptProgress) => void): Promise<UnlistenFn>
  onTranscriptReady(callback: (result: TranscriptReady) => void): Promise<UnlistenFn>
  onTranscriptError(callback: (failure: TranscriptFailure) => void): Promise<UnlistenFn>
  onFileDrop(callback: (path: string) => void): Promise<UnlistenFn>
  exportAudio(project: PreparedProject, trackId: string, label: string): Promise<string | null>
  exportVideo(project: PreparedProject, trackId: string, label: string): Promise<string | null>
  exportTranscript(
    project: PreparedProject,
    format: TranscriptFormat,
    speakerId: string | null,
    label: string,
  ): Promise<string | null>
  segmentPerson(request: PersonMaskRequest): Promise<PersonMaskResult | null>
  mediaUrl(path: string | null): string
}

function safeFilename(label: string): string {
  return label.replace(/[^A-Za-z0-9 _-]+/g, '').trim() || 'Voice'
}

export const tauriBackend: Backend = {
  async chooseVideo() {
    const selection = await open({
      multiple: false,
      directory: false,
      title: 'Choose a conversation video',
      filters: [
        { name: 'Video', extensions: ['mp4', 'mov', 'm4v', 'avi', 'mkv', 'webm'] },
      ],
    })
    return typeof selection === 'string' ? selection : null
  },

  probeVideo(path) {
    return invoke<VideoProbe>('probe_video', { path })
  },

  listRecentProjects() {
    return invoke<RecentProject[]>('list_recent_projects')
  },

  loadProject(manifestPath) {
    return invoke<PreparedProject>('load_prepared_project', { manifestPath })
  },

  startProcessing(videoPath) {
    return invoke('start_processing', { videoPath })
  },

  cancelProcessing() {
    return invoke('cancel_processing')
  },

  onProgress(callback) {
    return listen<ProcessingProgress>('processing-progress', (event) => callback(event.payload))
  },

  onComplete(callback) {
    return listen<PreparedProject>('processing-complete', (event) => callback(event.payload))
  },

  onError(callback) {
    return listen<string>('processing-error', (event) => callback(event.payload))
  },

  startTranscription(manifestPath) {
    return invoke('start_transcription', { manifestPath })
  },

  onTranscriptProgress(callback) {
    return listen<TranscriptProgress>('transcript-progress', (event) => callback(event.payload))
  },

  onTranscriptReady(callback) {
    return listen<TranscriptReady>('transcript-ready', (event) => callback(event.payload))
  },

  onTranscriptError(callback) {
    return listen<TranscriptFailure>('transcript-error', (event) => callback(event.payload))
  },

  async onFileDrop(callback) {
    return getCurrentWebview().onDragDropEvent((event) => {
      if (event.payload.type === 'drop' && event.payload.paths.length === 1) {
        callback(event.payload.paths[0])
      }
    })
  },

  async exportAudio(project, trackId, label) {
    const destination = await save({
      title: `Export ${label} audio`,
      defaultPath: `${safeFilename(label)}.mp3`,
      filters: [{ name: 'MP3 Audio', extensions: ['mp3'] }],
    })
    if (!destination) return null
    return invoke<string>('export_audio', {
      manifestPath: project.manifestPath,
      trackId,
      destination: destination.endsWith('.mp3') ? destination : `${destination}.mp3`,
    })
  },

  async exportVideo(project, trackId, label) {
    const destination = await save({
      title: `Export ${label} speaking clips`,
      defaultPath: `${safeFilename(label)} - Speaking Clips.mp4`,
      filters: [{ name: 'MP4 Video', extensions: ['mp4'] }],
    })
    if (!destination) return null
    return invoke<string>('export_video', {
      manifestPath: project.manifestPath,
      trackId,
      destination: destination.endsWith('.mp4') ? destination : `${destination}.mp4`,
    })
  },

  async exportTranscript(project, format, speakerId, label) {
    const extension = format
    const formatLabel = format === 'txt' ? 'Text' : format === 'vtt' ? 'WebVTT' : 'JSON'
    const destination = await save({
      title: `Export ${label} transcript`,
      defaultPath: `${safeFilename(label)} Transcript.${extension}`,
      filters: [{ name: `${formatLabel} Transcript`, extensions: [extension] }],
    })
    if (!destination) return null
    return invoke<string>('export_transcript', {
      manifestPath: project.manifestPath,
      format,
      speakerId,
      destination: destination.endsWith(`.${extension}`)
        ? destination
        : `${destination}.${extension}`,
    })
  },

  async segmentPerson(request) {
    try {
      return await invoke<PersonMaskResult | null>('segment_person', {
        requestId: request.requestId,
        frameBase64: request.frameBase64,
        faceX: request.faceX,
        faceY: request.faceY,
      })
    } catch (error) {
      console.info('Exact person ripple unavailable for this frame', error)
      return null
    }
  },

  mediaUrl(path) {
    if (!path) return ''
    return isTauri() ? convertFileSrc(path) : path
  },
}
