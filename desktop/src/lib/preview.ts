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
  transcript: {
    status: 'ready',
    document: {
      schemaVersion: 1,
      engine: 'FluidAudio',
      engineVersion: 'preview',
      model: 'parakeet-tdt-0.6b-v3-coreml',
      durationSeconds: 608.866667,
      processingSeconds: 2.4,
      words: [
        { text: 'The', startSeconds: 12, endSeconds: 12.2, confidence: 0.98, speakerId: 'preview-1' },
        { text: 'interesting', startSeconds: 12.2, endSeconds: 12.7, confidence: 0.96, speakerId: 'preview-1' },
        { text: 'part', startSeconds: 12.7, endSeconds: 13, confidence: 0.97, speakerId: 'preview-1' },
        { text: 'is', startSeconds: 13, endSeconds: 13.2, confidence: 0.99, speakerId: 'preview-1' },
        { text: 'hearing', startSeconds: 13.2, endSeconds: 13.6, confidence: 0.95, speakerId: 'preview-1' },
        { text: 'one', startSeconds: 13.6, endSeconds: 13.85, confidence: 0.98, speakerId: 'preview-1' },
        { text: 'voice.', startSeconds: 13.85, endSeconds: 14.3, confidence: 0.97, speakerId: 'preview-1' },
        { text: 'Exactly.', startSeconds: 23, endSeconds: 23.7, confidence: 0.96, speakerId: 'preview-2' },
      ],
      cues: [
        {
          cueId: 'cue-0001',
          speakerId: 'preview-1',
          startSeconds: 12,
          endSeconds: 14.3,
          text: 'The interesting part is hearing one voice.',
          wordIndices: [0, 1, 2, 3, 4, 5, 6],
        },
        {
          cueId: 'cue-0002',
          speakerId: 'preview-2',
          startSeconds: 23,
          endSeconds: 23.7,
          text: 'Exactly.',
          wordIndices: [7],
        },
      ],
    },
  },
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
  startTranscription: async () => undefined,
  onTranscriptProgress: noopSubscription,
  onTranscriptReady: noopSubscription,
  onTranscriptError: noopSubscription,
  onFileDrop: noopSubscription,
  exportAudio: async () => null,
  exportVideo: async () => null,
  exportTranscript: async () => null,
  segmentPerson: async () => null,
  mediaUrl: (path) => path ? `/@fs${path}` : '',
}
