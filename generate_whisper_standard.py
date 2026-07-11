#!/usr/bin/env python3
"""
Opción 1: Whisper Estándar + API Python yt-dlp + ffmpeg Resync
=============================================================
Usa la API nativa de Python para yt-dlp, evitando llamadas por consola de descarga,
e implementa alineación a nivel de palabra para máxima precisión.
"""
import os
import sys
import subprocess
import time
from pathlib import Path
import yt_dlp

def download_video(url, output_dir):
    print("\n[Opción 1] Descargando video con yt-dlp Python API...")
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': str(output_dir / '%(title)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'fixup': 'detect_or_warn',
        'nocheckcertificate': True,
        'quiet': False
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
    filepath = Path(filename)
    print(f"✅ Video descargado: {filepath.name}")
    return filepath

def extract_audio(video_path, output_dir):
    audio_path = output_dir / f"{video_path.stem}_audio.wav"
    print("\n[Opción 1] Extrayendo audio con FFmpeg + Resync...")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-af", "aresample=async=1", "-y", str(audio_path)
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return audio_path

def format_timestamp(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def transcribe(audio_path, model_name, language):
    import whisper
    import torch
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Opción 1] Cargando Whisper local en {device.upper()}...")
    model = whisper.load_model(model_name, device=device)
    
    print("[Opción 1] Transcribiendo con word_timestamps=True...")
    result = model.transcribe(
        str(audio_path),
        language=language,
        word_timestamps=True,
        fp16=(device == "cuda")
    )
    return result

def save_srt(result, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(result.get("segments", []), 1):
            start = format_timestamp(seg["start"])
            end = format_timestamp(seg["end"])
            f.write(f"{i}\n{start} --> {end}\n{seg['text'].strip()}\n\n")
    print(f"✅ Subtítulo generado: {output_path.name}")

def main():
    if len(sys.argv) < 2:
        print("Uso: python generate_whisper_standard.py <URL> [modelo] [idioma]")
        sys.exit(1)
        
    url = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "turbo"
    language = sys.argv[3] if len(sys.argv) > 3 else "en"
    
    out_dir = Path.cwd()
    video = download_video(url, out_dir)
    audio = extract_audio(video, out_dir)
    try:
        res = transcribe(audio, model_name, language)
        save_srt(res, out_dir / f"{video.stem}.srt")
    finally:
        if audio.exists():
            audio.unlink()

if __name__ == "__main__":
    main()
