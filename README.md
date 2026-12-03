# AutoClip AI – Automated Video Highlight Generator

AutoClip is a Python-based video automation tool that identifies high-energy moments in long-form videos and automatically converts them into short highlight clips.

Instead of manually reviewing hours of video, AutoClip analyzes audio intensity, identifies interesting segments, and extracts selected portions using FFmpeg.

It supports both YouTube URLs and locally stored video files, with optional automatic captions and vertical video formatting.

## Features

- **YouTube Video Support:** Process videos directly from YouTube without downloading the entire video.
- **Local Video Processing:** Generate highlights from locally stored video files.
- **Audio Energy Analysis:** Uses RMS (Root Mean Square) to measure audio intensity and identify high-energy moments.
- **Automatic Highlight Detection:** Uses a rolling median baseline to identify sudden increases in audio intensity.
- **Smart Clip Selection:** Selects high-scoring, non-overlapping video segments.
- **Vertical Video Conversion:** Converts clips into a 9:16 format suitable for YouTube Shorts, Instagram Reels, and TikTok.
- **Split-Screen Layout:** Supports facecam and gameplay split-screen formatting.
- **Automatic Captions:** Uses Faster-Whisper for speech transcription and synchronized subtitles.
- **Clip Reports:** Generates a JSON report containing clip timestamps and excitement scores.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| NumPy | Audio processing and numerical calculations |
| FFmpeg | Audio analysis and video editing |
| yt-dlp | YouTube audio and video extraction |
| Faster-Whisper | Speech recognition and captions |
| argparse | Command-line interface |
| JSON | Exporting clip metadata |

## How It Works

1. **Input:** Provide a YouTube URL or local video file.
2. **Audio Extraction:** Extracts audio for analysis. For YouTube, only the audio is initially downloaded.
3. **Audio Analysis:** Calculates RMS loudness for every second of audio.
4. **Highlight Detection:** Compares audio intensity against a rolling median baseline to identify high-energy moments.
5. **Clip Selection:** Selects the highest-scoring non-overlapping time windows.
6. **Video Extraction:** Downloads only the selected YouTube video sections or cuts them from a local video.
7. **Post-Processing:** Optionally applies vertical formatting, split-screen layouts, and captions.
8. **Export:** Saves generated clips and a JSON report.

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AutoClip-AI
```

### 2. Install Python dependencies

```bash
pip install numpy yt-dlp
```

### 3. Install FFmpeg

FFmpeg and FFprobe must be installed and accessible through your system PATH.

### 4. Install a JavaScript runtime

For YouTube processing, Deno or Node.js is recommended because yt-dlp uses a JavaScript runtime for YouTube support.

### 5. Install optional caption dependency

```bash
pip install faster-whisper
```

The first caption-generation run downloads the selected Whisper model.

## Usage

### Process a YouTube video

Generate 5 highlight clips:

```bash
python auto_clip_v1_2.py "YOUTUBE_URL"
```

Generate 8 clips:

```bash
python auto_clip_v1_2.py "YOUTUBE_URL" --n 8
```

### Process a local video

```bash
python auto_clip_v1_2.py input.mp4 --n 5 --len 30
```

### Generate vertical clips

```bash
python auto_clip_v1_2.py input.mp4 --n 5 --vertical
```

### Generate clips with automatic captions

```bash
python auto_clip_v1_2.py input.mp4 --n 5 --captions
```

### Customize clip generation

```bash
python auto_clip_v1_2.py input.mp4 --n 8 --len 30 --lead 6 --min-gap 30
```

### Generate split-screen videos

```bash
python auto_clip_v1_2.py input.mp4 --split --facecam 0.72,0.03,0.26,0.36
```

## Command-Line Options

| Argument | Description |
|---|---|
| `--n` | Number of clips to generate |
| `--len` | Duration of each clip in seconds |
| `--lead` | Seconds of buildup before a detected highlight |
| `--min-gap` | Minimum separation between selected clips |
| `--out` | Output directory |
| `--vertical` | Convert clips to 9:16 format |
| `--captions` | Generate and burn subtitles |
| `--model` | Whisper model size |
| `--lang` | Speech language |
| `--split` | Enable split-screen layout |
| `--facecam` | Facecam coordinates as frame fractions |
| `--face-share` | Screen height allocated to facecam |
| `--game-x` | Horizontal crop position for gameplay |
| `--caption-style` | Select spicy or plain captions |
| `--hl` | Select spoken-word highlight color |

## Output Structure

```text
AutoClip-AI/
│
├── auto_clip_v1_2.py
├── README.md
│
└── clips/
    ├── clip_01.mp4
    ├── clip_02.mp4
    ├── clip_03.mp4
    └── clips.json
```

## Screenshots

### Project Interface / Execution
![Project Execution](screenshots/screenshot1.png)

### Generated Video Highlights
![Project Execution](screenshots/screenshot2.png)

### Caption Generation
![Project Execution](screenshots/screenshot3.png)


The `clips.json` file contains information about generated clips, including:

- Clip filename
- Start timestamp
- End timestamp
- Excitement score

## Technical Implementation

### Audio Energy Detection

The project uses RMS (Root Mean Square) to calculate audio energy for each second.

It then compares the measured energy against a rolling median baseline to identify sudden increases in audio intensity.

### Highlight Selection Algorithm

A greedy selection approach identifies the highest-scoring time windows while preventing overlapping or closely spaced clips.

### Speech Recognition

Faster-Whisper provides word-level timestamps, allowing synchronized subtitles with individual spoken-word highlighting.

## Future Improvements

- Semantic highlight detection using machine learning.
- Scene-change and visual activity detection.
- Automatic face tracking and intelligent cropping.
- Web-based interface for video uploads and clip management.
- More advanced highlight ranking using audio and visual signals.

## Author

**Darshan Gowda**

MCA Graduate | Full Stack Developer | Python Enthusiast

GitHub: https://github.com/darshangowdanan

---

*This project was developed to explore Python automation, audio signal processing, video manipulation, and practical media-processing workflows.*
