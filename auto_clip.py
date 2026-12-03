#!/usr/bin/env python3
"""auto_clips.py - fully automatic highlight clips from a YouTube link or a video file.

    python auto_clips.py "https://www.youtube.com/live/XXXX" --n 8
    python auto_clips.py stream.mp4 --n 5 --len 30 --vertical

For a YouTube link it does NOT download the whole video (that can be 10+ GB):
  1. Downloads only the AUDIO (small) with yt-dlp.
  2. Measures loudness second by second and finds the most intense stretches
     (loud reactions, shouting, hype moments).
  3. Picks the top N non-overlapping windows of --len seconds.
  4. Downloads ONLY those sections of the video, as clips/clip_01.mp4, ...
     plus clips/clips.json listing the start time and score of each.

For a local video file it skips the downloads and cuts the clips with ffmpeg.

Add --captions to burn subtitles onto every clip (free local Whisper model,
no API key; first run downloads the model).

Requirements:  pip install numpy yt-dlp    and ffmpeg on your PATH.
For --captions also:  pip install faster-whisper
Strongly recommended: Node.js or Deno installed. Without one, YouTube throttles
yt-dlp to a crawl.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SR = 8000  # analysis sample rate (Hz); plenty for loudness


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def js_runtime_args():
    """yt-dlp needs a JS runtime for YouTube; without one downloads get throttled."""
    if shutil.which("deno"):
        return []  # deno is enabled by default
    for rt in ("node", "bun"):
        if shutil.which(rt):
            return ["--js-runtimes", rt]
    print("NOTE: no JavaScript runtime (Deno or Node.js) found. YouTube may throttle "
          "downloads to a crawl.\n      Fix: install Node.js from nodejs.org (or "
          "'winget install DenoLand.Deno'), then run again.")
    return []


def need(tool):
    if shutil.which(tool) is None:
        sys.exit(f"{tool} not found. Install it first (see the top of this script).")


def download_audio(url: str, workdir: Path, js: list) -> Path:
    """Download just the audio track (small) for analysis."""
    need("yt-dlp")
    workdir.mkdir(parents=True, exist_ok=True)
    print("Downloading audio only (small)...")
    run(["yt-dlp", "-f", "ba/b", "--no-playlist", *js,
         "-o", str(workdir / "audio.%(ext)s"), url])
    files = [f for f in workdir.glob("audio.*") if f.suffix not in (".part", ".ytdl")]
    if not files:
        sys.exit("Audio download finished but no file was found.")
    return files[0]


def download_section(url: str, start: int, end: int, out: Path,
                     max_height: int, js: list) -> bool:
    """Download only [start, end] seconds of the video. Returns True on success."""
    fmt = f"bv*[height<={max_height}]+ba/b[height<={max_height}]/b"
    tmpl = str(out.with_suffix("")) + ".%(ext)s"
    try:
        run(["yt-dlp", "-f", fmt, "--no-playlist", *js,
             "--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts",
             "--merge-output-format", "mp4", "-o", tmpl, url])
    except subprocess.CalledProcessError:
        return False
    return out.exists()


def energy_per_second(media: Path) -> np.ndarray:
    """Loudness (dB) for every second of the audio."""
    r = run(["ffmpeg", "-v", "error", "-i", str(media), "-vn", "-ac", "1",
             "-ar", str(SR), "-f", "s16le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    n = len(x) // SR
    if n == 0:
        sys.exit("No audio found.")
    x = x[: n * SR].reshape(n, SR)
    rms = np.sqrt((x ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-9)


def excitement(db: np.ndarray, baseline_win: int = 300) -> np.ndarray:
    """How far each second rises above its local baseline (rolling median)."""
    n = len(db)
    base = np.empty(n, dtype=np.float32)
    half = baseline_win // 2
    for i in range(n):
        base[i] = np.median(db[max(0, i - half): min(n, i + half + 1)])
    e = np.clip(db - base, 0, None)
    e[db < -50] = 0  # ignore near-silence
    return e


def pick_windows(e: np.ndarray, length: int, n_clips: int, min_gap: int, lead: int = 0):
    """Greedy: best-scoring window, block its neighbourhood, repeat.

    lead > 0 adds a build-up: once a window is chosen we find the second where the
    loud part actually BEGINS and start the clip `lead` seconds before that, so the
    viewer sees the setup / suspense first and then the big moment."""
    n = len(e)
    length = min(length, n)
    cs = np.concatenate([[0.0], np.cumsum(e)])
    scores = (cs[length:] - cs[:-length]).astype(np.float64).copy()
    smooth = np.convolve(e, np.ones(3) / 3, mode="same")  # ignore 1-second blips
    picks = []
    tries = 0
    while len(picks) < n_clips and scores.size and scores.max() > 0 \
            and tries < 10 * n_clips + 50:
        tries += 1
        s = int(scores.argmax())
        sc = float(scores[s])
        lo, hi = max(0, s - length - min_gap), min(len(scores), s + length + min_gap)
        scores[lo:hi] = -1
        start = s
        if lead > 0:
            seg = smooth[s:s + length]
            onset = s + int(np.argmax(seg >= 0.5 * seg.max()))  # first loud second
            start = int(max(0, min(onset - lead, n - length)))
        if any(abs(start - p) < length + min_gap for p, _ in picks):
            continue  # shifting the start made it crowd an earlier clip; skip it
        picks.append((start, sc))
    return sorted(picks)


def cut_local(video: Path, start: float, length: float, out: Path):
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(video),
         "-t", f"{length:.2f}", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
         str(out)])


def make_vertical(clip: Path):
    """Centre-crop a finished clip to 9:16 (for Shorts/Reels/TikTok), in place."""
    tmp = clip.with_name(clip.stem + "_v.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf",
         "crop=ih*9/16:ih,scale=1080:1920", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-c:a", "copy", str(tmp)])
    tmp.replace(clip)


def make_split(clip: Path, facecam, game_x: float, face_share: float = 0.3):
    """1080x1920 split-screen, in place: face cam on top (face_share of the height),
    the rest of the stream below. facecam = [x, y, w, h] as fractions of the frame."""
    x, y, w, h = facecam
    gx = min(max(game_x, 0.0), 1.0)
    top_h = int(round(1920 * face_share / 2)) * 2   # even number of pixels
    bot_h = 1920 - top_h
    fc = (f"[0:v]split=2[a][b];"
          f"[a]crop=trunc(iw*{w}):trunc(ih*{h}):trunc(iw*{x}):trunc(ih*{y}),"
          f"scale=1080:{top_h}:force_original_aspect_ratio=increase,"
          f"crop=1080:{top_h}[top];"
          f"[b]scale=1080:{bot_h}:force_original_aspect_ratio=increase,"
          f"crop=1080:{bot_h}:(iw-1080)*{gx}:(ih-{bot_h})/2[bot];"
          f"[top][bot]vstack=inputs=2[v]")
    tmp = clip.with_name(clip.stem + "_split.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-filter_complex", fc,
         "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "20", "-c:a", "copy", str(tmp)])
    tmp.replace(clip)


def load_whisper(size: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("Captions need faster-whisper. Install it with:  pip install faster-whisper")
    print(f"Loading Whisper '{size}' model (the first run downloads it)...")
    return WhisperModel(size, device="cpu", compute_type="int8")


def load_audio_16k(clip: Path) -> np.ndarray:
    """Decode the clip's audio with ffmpeg (16 kHz mono float32) for Whisper.
    Done here so we don't depend on faster-whisper's PyAV audio reader."""
    r = run(["ffmpeg", "-v", "error", "-i", str(clip), "-vn", "-ac", "1",
             "-ar", "16000", "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32)


def transcribe_words(model, clip: Path, lang):
    """Return [(start, end, word), ...] for the clip's speech."""
    segments, _ = model.transcribe(load_audio_16k(clip), language=lang,
                                   word_timestamps=True, vad_filter=True)
    words = []
    for seg in segments:
        for w in (seg.words or []):
            t = w.word.strip()
            if t:
                words.append((float(w.start), float(w.end), t))
    return words


def group_words(words, max_words=3, max_gap=0.6):
    """Short on-screen chunks (about 3 words), like Shorts/Reels captions."""
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= max_words or w[0] - cur[-1][1] > max_gap
                    or cur[-1][2][-1] in ".?!,"):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    out = []
    for i, c in enumerate(chunks):
        start = c[0][0]
        end = max(c[-1][1], start + 0.2)
        if i + 1 < len(chunks):
            nxt = chunks[i + 1][0][0]
            if nxt > start and nxt - end < 0.3:
                end = nxt  # hold the caption until the next one appears
        out.append((start, end, " ".join(x[2] for x in c), list(c)))
    return out


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# highlight colours, written as BGR hex because that is what ASS subtitles use
HL_COLORS = {"yellow": "00FFFF", "green": "00FF00", "pink": "B469FF",
             "cyan": "FFFF00", "orange": "00A5FF", "red": "3C3CFF"}


def ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def probe_size(clip: Path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0", str(clip)],
            capture_output=True, text=True)
    w, h = r.stdout.strip().split(",")[:2]
    return int(w), int(h)


def build_ass(chunks, W: int, H: int, vertical: bool, center: bool, seam: float,
              hl: str) -> str:
    """'Shorts-style' captions: big heavy text, thick outline, and the word being
    spoken lights up in a colour and pops slightly bigger."""
    size = round(H * (0.048 if vertical else 0.075))
    outline = max(3, round(H * 0.0045))
    shadow = max(1, round(H * 0.0016))
    margin_v = round(H * (0.18 if vertical else 0.06))
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {W}\nPlayResY: {H}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Arial Black,{size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},{shadow},2,{round(W * 0.05)},{round(W * 0.05)},"
        f"{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n")
    place = f"{{\\an5\\pos({W // 2},{round(H * seam)})}}" if center else ""
    lines = []
    for start, end, _text, words in chunks:
        for j in range(len(words)):
            ev_start = start if j == 0 else words[j][0]
            ev_end = end if j == len(words) - 1 else words[j + 1][0]
            if ev_end <= ev_start:
                ev_end = ev_start + 0.05
            parts = []
            for k, (_, _, wt) in enumerate(words):
                wt = wt.upper().replace("{", "").replace("}", "").replace("\\", "")
                if k == j:  # the word being spoken: colour + quick "pop" in size
                    parts.append(f"{{\\1c&H{hl}&\\fscx88\\fscy88"
                                 f"\\t(0,100,\\fscx118\\fscy118)}}{wt}"
                                 "{\\1c&HFFFFFF&\\fscx100\\fscy100}")
                else:
                    parts.append(wt)
            lines.append(f"Dialogue: 0,{ass_time(ev_start)},{ass_time(ev_end)},Default,,"
                         f"0,0,0,,{place}{' '.join(parts)}")
    return head + "\n".join(lines) + "\n"


def burn_captions(clip: Path, chunks, vertical: bool, upper: bool, center: bool = False,
                  seam: float = 0.5, style: str = "spicy", hl: str = "yellow"):
    """Write clip_NN.srt next to the clip and burn the captions into the video."""
    srt = clip.with_suffix(".srt")
    up = upper or style == "spicy"
    blocks = [f"{i}\n{srt_time(s)} --> {srt_time(e)}\n{t.upper() if up else t}\n"
              for i, (s, e, t, _w) in enumerate(chunks, 1)]
    srt.write_text("\n".join(blocks), encoding="utf-8")
    ass = None
    if style == "plain":
        size = 13 if vertical else 18  # relative to a 288px-high canvas
        fstyle = (f"FontName=Arial,FontSize={size},Bold=1,PrimaryColour=&H00FFFFFF,"
                  "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Shadow=0,"
                  # Alignment=2 means bottom-centre in every ffmpeg/libass version; the
                  # split variant lifts it so the text sits on the face/game seam, which
                  # is `seam` of the way down the frame (canvas is 288 units high)
                  + (f"Alignment=2,MarginV={round((1 - seam) * 288 - 7)}" if center
                     else "Alignment=2,MarginV=25"))
        vf = f"subtitles={srt.name}:force_style='{fstyle}'"
    else:
        W, H = probe_size(clip)
        ass = clip.with_suffix(".ass")
        ass.write_text(build_ass(chunks, W, H, vertical, center, seam,
                                 HL_COLORS.get(hl, HL_COLORS["yellow"])),
                       encoding="utf-8")
        vf = f"ass={ass.name}"
    tmp = clip.with_name(clip.stem + "_cap.mp4")
    # run inside the clip folder with bare file names: avoids Windows path
    # escaping problems (C:\ colons) in ffmpeg's subtitle filters
    run(["ffmpeg", "-v", "error", "-y", "-i", clip.name, "-vf", vf, "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "20", "-c:a", "copy", tmp.name],
        cwd=str(clip.parent))
    tmp.replace(clip)
    if ass is not None:
        ass.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="YouTube URL or path to a video file")
    ap.add_argument("--n", type=int, default=5, help="number of clips (default 5)")
    ap.add_argument("--len", type=int, default=30, help="clip length in seconds (default 30)")
    ap.add_argument("--lead", type=int, default=6,
                    help="seconds of build-up before the loud moment starts, so viewers "
                         "feel the suspense (default 6; 0 = start right at the loud part)")
    ap.add_argument("--min-gap", type=int, default=30,
                    help="min seconds between clips (default 30)")
    ap.add_argument("--out", default="clips", help="output folder (default ./clips)")
    ap.add_argument("--max-height", type=int, default=None,
                    help="max resolution of downloaded clips (default 720, or 1080 "
                         "with --split so the face stays sharp)")
    ap.add_argument("--split", action="store_true",
                    help="vertical split-screen: face cam on top half, rest below")
    ap.add_argument("--facecam", default=None,
                    help="face cam box as fractions of the frame: x,y,w,h  "
                         "e.g. 0.72,0.03,0.26,0.36 (needed with --split)")
    ap.add_argument("--face-share", type=float, default=0.3,
                    help="with --split: fraction of the screen height used by the face "
                         "(default 0.3 = 30%% face on top, 70%% gameplay below)")
    ap.add_argument("--game-x", type=float, default=0.5,
                    help="with --split: which part of the frame the bottom half shows "
                         "horizontally, 0=left 0.5=centre 1=right (default 0.5)")
    ap.add_argument("--vertical", action="store_true", help="crop clips to 9:16")
    ap.add_argument("--captions", action="store_true",
                    help="burn subtitles into each clip (local Whisper, no API key)")
    ap.add_argument("--model", default="small",
                    help="Whisper model: tiny, base, small, medium (default small)")
    ap.add_argument("--lang", default=None,
                    help="speech language code, e.g. en (default: auto-detect)")
    ap.add_argument("--upper", action="store_true",
                    help="UPPERCASE captions (always on in the spicy style)")
    ap.add_argument("--caption-style", choices=["spicy", "plain"], default="spicy",
                    help="spicy = big bold text, spoken word highlighted + pops "
                         "(default); plain = simple white text")
    ap.add_argument("--hl", default="yellow", choices=sorted(HL_COLORS),
                    help="highlight colour of the spoken word (default yellow)")
    a = ap.parse_args()

    facecam = None
    if a.split:
        if not a.facecam:
            sys.exit("--split needs --facecam x,y,w,h (fractions of the frame, e.g. "
                     "0.72,0.03,0.26,0.36 for a box in the top-right corner).")
        try:
            facecam = [float(v) for v in a.facecam.split(",")]
            x, y, w, h = facecam
            assert w > 0 and h > 0 and x >= 0 and y >= 0
            assert x + w <= 1.001 and y + h <= 1.001
        except (ValueError, AssertionError):
            sys.exit("--facecam must be four numbers between 0 and 1: x,y,w,h where "
                     "x,y is the box's top-left corner and the box stays inside the frame.")
        if not 0.1 <= a.face_share <= 0.9:
            sys.exit("--face-share must be between 0.1 and 0.9 (0.3 = 30% face, 70% game).")
    max_height = a.max_height or (1080 if a.split else 720)

    need("ffmpeg")
    model = load_whisper(a.model) if a.captions else None  # fail early, before downloads
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.source)
    is_file = src.exists()

    if is_file:
        analysis_media, js = src, []
    else:
        js = js_runtime_args()
        analysis_media = download_audio(a.source, out / "_download", js)

    print("Analysing audio...")
    e = excitement(energy_per_second(analysis_media))
    total = len(e)
    print(f"Length: {total / 3600:.2f} h ({total / 60:.0f} min)")
    picks = pick_windows(e, a.len, a.n, a.min_gap, a.lead)
    if not picks:
        sys.exit("Could not find any standout moments (audio too flat?).")

    best = max(s for _, s in picks)
    report = []
    for i, (s, score) in enumerate(picks, 1):
        length = min(a.len, total - s)
        path = out / f"clip_{i:02d}.mp4"
        stamp = f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}"
        print(f"Clip {i}/{len(picks)}  at {stamp} (+{length:.0f}s)  "
              f"excitement {100 * score / best:.0f}%")
        if is_file:
            cut_local(src, s, length, path)
            ok = True
        else:
            ok = download_section(a.source, s, int(s + length), path, max_height, js)
        if not ok:
            print(f"  WARNING: could not get clip {i}; skipping it.")
            continue
        if a.split:
            make_split(path, facecam, a.game_x, a.face_share)
        elif a.vertical:
            make_vertical(path)
        if model is not None:
            chunks = group_words(transcribe_words(model, path, a.lang))
            if chunks:
                burn_captions(path, chunks, a.vertical or a.split, a.upper,
                              center=a.split, seam=a.face_share,
                              style=a.caption_style, hl=a.hl)
            else:
                print(f"  (no speech found in clip {i}, left without captions)")
        report.append({"file": path.name, "start_s": s, "end_s": round(s + length, 2),
                       "start": stamp, "excitement_pct": round(100 * score / best)})

    (out / "clips.json").write_text(json.dumps(report, indent=2))
    if not is_file:
        shutil.rmtree(out / "_download", ignore_errors=True)
    print(f"\nDone. {len(report)} clips in {out.resolve()}")


if __name__ == "__main__":
    main()
