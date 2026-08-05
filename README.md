<p align="center">
  <img src="desktop/src/assets/selective-hearing-mark.svg" width="84" alt="Selective Hearing logo">
</p>

<h1 align="center">Selective Hearing</h1>

<p align="center">
  Click a person in a video and listen to their voice.
</p>

Selective Hearing is a local-first macOS experiment that connects faces to voices in a
video. It prepares the video once, lets you select a person on screen, and switches to a
cached audio track for that person without interrupting playback.

The app is an early technical preview. It is built for transparent local experimentation,
not yet distributed as a signed or notarized macOS release.

The current `.app` and DMG are development artifacts, not portable installers. They resolve
the Python processing engine and FFmpeg from the source checkout used to build them. Use
the repository launcher on that Mac; self-contained runtime packaging remains future work.

## Highlights

- Click a visible person or their portrait to switch voices.
- Switch tracks without restarting or reloading the video.
- Reopen prepared videos instantly from the recent-projects view.
- Export an isolated voice as MP3.
- Export a shareable video containing only that person's speaking segments.
- Follow a local, word-timed transcript while the video plays.
- Search dialogue, jump to any spoken moment, and filter by person.
- Export the whole transcript or one person's words as TXT, WebVTT, or JSON.
- Keep source videos, derived audio, and face data on the local Mac.
- Resume interrupted preparation from validated intermediate artifacts.

## How It Works

1. FFmpeg creates synchronized playback and 16 kHz analysis audio.
2. OpenCV YuNet and SFace detect, track, and reconnect faces across scenes.
3. FluidAudio identifies distinct voices and their speaking intervals.
4. LR-ASD scores visible speech to associate each persistent face with a voice.
5. The pipeline renders and caches one timeline-aligned focus track per reliable match.
6. The Tauri player switches between those tracks while the original video keeps playing.
7. Parakeet TDT v3 transcribes the aligned original audio on the Apple Neural Engine.
   Timestamped words are linked to each reliable speaker's activity and cached beside the
   prepared project.

The public build intentionally does not include the former WeSep-derived overlap separator
because the upstream source has no redistribution license. During simultaneous speech,
the selected track can therefore contain the overlapping voice. Non-overlapping turns,
which make up most conversational footage, remain isolated.

## Requirements

- macOS 14 or newer
- Python 3.11 or newer (the repository includes a `.python-version`)
- Node.js 20.19+ or 22.12+ (the repository includes an `.nvmrc`)
- Swift 6 through Xcode Command Line Tools
- FFmpeg and FFprobe

Development and testing have focused on Apple silicon. Intel Macs are not currently part
of the test matrix.

## Quick Start

```bash
git clone https://github.com/skamal23/selective-hearing.git
cd selective-hearing

# With nvm installed:
nvm install
nvm use

./scripts/bootstrap.sh
./run-desktop.command
```

The bootstrap script creates `.venv`, installs locked frontend dependencies, downloads
model files with SHA-256 verification, and builds the two native Swift helpers. Model
weights and generated artifacts are stored locally and are not committed to Git.

Opening a prepared video never waits for transcription. The transcript starts in the
background and becomes available in the player when ready. The first transcript downloads
the Parakeet Core ML model once; later runs use the local model cache. On the development
Mac, a cached-model test transcribed a 10:08 conversation in about 4.3 seconds. Actual speed
varies by Mac and video length.

Prepared projects are written to:

```text
~/Movies/Selective Hearing/
```

## Best Results

Selective Hearing works best with interviews, podcasts, panels, and other footage where:

- faces are reasonably large and visible for several seconds;
- speakers take mostly separate turns;
- speech is clear and not overwhelmed by music or effects;
- the edited video preserves continuous audio and video timing.

Results can degrade with tiny or heavily occluded faces, dubbed footage, rapid cuts,
identical-looking participants, severe background noise, and sustained overlapping speech.
The app hides people when it cannot make a reliable face-to-voice association rather than
presenting a low-confidence result.

Transcription supports 25 European languages. Accuracy can decline with unsupported
languages, heavy accents, crosstalk, music, poor recordings, and specialized names.
Dialogue that cannot be assigned to one reliable visible person remains in the full
conversation transcript as an unknown speaker rather than being attributed by guesswork.

## Development

Run the Python suite:

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest
.venv/bin/ruff check src tests
```

Run the React suite:

```bash
cd desktop
npm test
npm run lint
npm run build
```

Run native checks:

```bash
cargo test --manifest-path desktop/src-tauri/Cargo.toml
swift build --package-path native/diarizer -c release
./scripts/test-person-mask.sh
```

Tests marked `real_model` and `long_media` are opt-in because they require model downloads,
external media, or substantially more time. See the marker descriptions in
`pyproject.toml`.

## Architecture

```text
React + TypeScript
        |
     Tauri IPC
        |
 Python processing bridge
   |        |          |
 OpenCV  FluidAudio  FFmpeg
            |
      Parakeet Core ML
        |
 Swift Vision helper
```

- `desktop/` contains the React interface and Tauri host.
- `src/selective_hearing/` contains media validation, tracking, association, caching,
  export, and bridge code.
- `native/diarizer/` wraps FluidAudio for local speaker diarization and transcription.
- `native/person-mask/` generates the one-shot person-selection ripple mask.
- `tests/` covers pipeline behavior, media safety, caching, export, and model contracts.

## Privacy

Processing runs locally. The app does not require an account, API key, analytics service,
or cloud upload. Network access is used to install dependencies and download declared
model assets. The Parakeet transcription model is fetched on the first transcript and
then runs from the local FluidAudio cache; video and audio are not uploaded.

## License

Project code is released under the [MIT License](LICENSE). Model weights and adapted
third-party components retain their original terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
