# Player Transcript Layout And Ripple Accuracy Design

## Goal

Keep transcripts fully usable without covering the video, and make person-selection
feedback accurately follow the selected person without stale or misplaced flashes.

## Transcript Layout

Opening a transcript changes the player workspace from two columns to three:

1. The existing voice rail remains on the left.
2. The video and activity timeline remain together in the center.
3. The transcript occupies a dedicated column on the right.

The transcript is part of normal grid layout rather than an absolutely positioned
overlay. It therefore cannot cover the video, transport controls, or activity
timeline. Closing it returns the center media area to the available width. The
video element remains mounted throughout both transitions so playback and audio
synchronization are uninterrupted.

The right column is 360 pixels wide on large windows and may shrink to 320 pixels.
When the window cannot support three readable columns, the transcript moves below
the center media area as a bounded panel. It must never overlap the video. Existing
conversation and per-person transcript buttons continue to choose the transcript
scope, and selecting a different scope while open updates the same panel.

## Ripple Geometry

The immediate click pulse continues to appear at the exact pointer position. The
person-mask request uses that same normalized pointer position within the displayed
video, rather than the center of a potentially stale face observation.

Each request records the captured video time and selected speaker. When the mask
returns, the player compares the person's face center at capture time with the
latest visible face center and translates the mask by that on-screen movement.
The translation is clamped to the displayed video rectangle. A response is not
shown when it belongs to an older click, arrives after the effect's useful lifetime,
or the selected person can no longer be located reliably. In those cases the
accurate immediate click pulse remains the complete feedback.

Only one ripple generation may be visible. A newer click invalidates all pending
work from earlier clicks, and closing or unmounting the player cancels scheduled
visual updates. The video and audio are never paused, sought, or reloaded for the
effect.

## Boundaries

No new segmentation model or dependency is introduced. The existing macOS Vision
person-instance mask helper remains responsible only for returning a full-frame
mask for the provided image and point. Coordinate conversion, motion compensation,
staleness, and animation lifetime stay in the React player where the current video
geometry is known.

## Testing

Component tests verify that the open transcript participates in workspace layout,
does not replace the video, and remains scoped correctly. Geometry tests cover
letterboxed video, exact normalized click coordinates, face-center displacement,
clamping, stale responses, superseded requests, and missing current observations.
Playback tests verify that neither opening the transcript nor selecting a person
pauses, seeks, or reloads the video.

The completed debug app is visually checked at wide and compact window sizes. The
transcript must not cover media at either size, and ripple checks use multiple
people at different vertical positions in a real prepared video.
