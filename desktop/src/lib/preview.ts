import type { UnlistenFn } from '@tauri-apps/api/event'

import type { Backend } from './backend'
import type { PreparedProject, RecentProject, Speaker } from './types'

const ROOT = '/preview/selective-hearing'
const THUMBNAILS = [null, null, null, null]

const makeActivity = (offset: number): [number, number][] =>
  Array.from({ length: 13 }, (_, index) => {
    const start = 12 + offset + index * 43
    return [start, Math.min(start + 8 + (index % 4) * 2, 608)]
  })

const TRACK_IDS = [
  'focus-person-0005',
  'focus-person-0006',
  'focus-person-0007',
  'focus-person-0012',
]

const speakers: Speaker[] = THUMBNAILS.map((thumbnailPath, index) => ({
  speakerId: `preview-${index + 1}`,
  label: `Person ${index + 1}`,
  trackId: TRACK_IDS[index],
  thumbnailPath,
  activity: makeActivity(index * 11),
  observations: [],
}))

export const previewProject: PreparedProject = {
  manifestPath: `${ROOT}/manifest.json`,
  rootPath: ROOT,
  sourceVideoPath: `${ROOT}/source.mp4`,
  video: { width: 1280, height: 720, frameRate: 30, durationSeconds: 608.866667 },
  tracks: [
    {
      trackId: 'original',
      label: 'Original',
      speakerId: null,
      path: `${ROOT}/audio/original-playback.wav`,
    },
    ...speakers.map((speaker) => ({
      trackId: speaker.trackId,
      label: speaker.label,
      speakerId: speaker.speakerId,
      path: `${ROOT}/audio/focus/${speaker.trackId}.wav`,
    })),
  ],
  speakers,
}

export const previewVideo = {
  path: `${ROOT}/source.mp4`,
  width: 1280,
  height: 720,
  frameRate: 30,
  durationSeconds: 608.866667,
}

const previewRecents: RecentProject[] = [
  {
    manifestPath: previewProject.manifestPath,
    title: 'Studio Conversation',
    durationSeconds: previewProject.video.durationSeconds,
    voiceCount: 4,
    thumbnailPath: THUMBNAILS[0],
    modifiedNs: 1,
  },
  {
    manifestPath: '/preview/roundtable/manifest.json',
    title: 'Design Roundtable',
    durationSeconds: 343,
    voiceCount: 3,
    thumbnailPath: THUMBNAILS[1],
    modifiedNs: 0,
  },
]

const noopSubscription = async (): Promise<UnlistenFn> => () => undefined

export const previewBackend: Backend = {
  chooseVideo: async () => null,
  probeVideo: async () => previewVideo,
  listRecentProjects: async () => previewRecents,
  loadProject: async () => previewProject,
  startProcessing: async () => undefined,
  cancelProcessing: async () => undefined,
  onProgress: noopSubscription,
  onComplete: noopSubscription,
  onError: noopSubscription,
  onFileDrop: noopSubscription,
  exportAudio: async () => null,
  exportVideo: async () => null,
  segmentPerson: async () => null,
  mediaUrl: (path) => path ? `/@fs${path}` : '',
}
