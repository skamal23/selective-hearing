export type Observation = [
  timeSeconds: number,
  x: number,
  y: number,
  width: number,
  height: number,
]

export type TimeRange = [startSeconds: number, endSeconds: number]

export interface Speaker {
  speakerId: string
  label: string
  trackId: string
  thumbnailPath: string | null
  activity: TimeRange[]
  observations: Observation[]
}

export interface AudioTrack {
  trackId: string
  label: string
  speakerId: string | null
  path: string
}

export interface PreparedProject {
  manifestPath: string
  rootPath: string
  sourceVideoPath: string
  video: {
    width: number
    height: number
    frameRate: number
    durationSeconds: number
  }
  tracks: AudioTrack[]
  speakers: Speaker[]
}

export interface RecentProject {
  manifestPath: string
  title: string
  durationSeconds: number
  voiceCount: number
  thumbnailPath: string | null
  modifiedNs: number
}

export interface VideoProbe {
  path: string
  width: number
  height: number
  frameRate: number
  durationSeconds: number
}

export interface ProcessingProgress {
  value: number
  message: string
}

export interface PersonMaskRequest {
  requestId: number
  frameBase64: string
  faceX: number
  faceY: number
}

export interface PersonMaskResult {
  requestId: number
  pngBase64: string
}
