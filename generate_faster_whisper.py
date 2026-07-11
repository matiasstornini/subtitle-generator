#!/usr/bin/env python3
"""
Opción 2: Faster-Whisper (CTranslate2) + APIs Nativas
===================================================
Usa la biblioteca faster-whisper, que reescribe Whisper en C++ (CTranslate2).
Es 4x más rápida, consume la mitad de VRAM y evita los bucles de repetición
que a veces causan desincronización del tiempo.
"""
import os
import sys
import subprocess
from pathlib import Path
import yt_dlp

def check_requirements():
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("Instalando faster-whisper...")
        subprocess.run([sys.executable, "-m", "pip", "install", "faster-whisper"], check=True)

def download_video(url, output_dir):
    print("\n[Opción 2] Descargando video con yt-dlp...")
    ydl_opts = {
        'format': 'best[ext=mp4]/best',
        'outtmpl': str(output_dir / '%(title)s.%(ext)s'),
        'merge_output_format': 'mp4',
        'fixup': 'detect_or_warn',
        'correct_pts': True,
        'nocheckcertificate': True
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
    return Path(filename)

def extract_audio(video_path, output_dir):
    audio_path = output_dir / f"{video_path.stem}_audio.wav"
    print("\n[Opción 2] Extrayendo audio con FFmpeg + Resync...")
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
    from faster_whisper import WhisperModel
    import torch
    
    if model_name == "turbo":
        model_size = "large-v3-turbo"
    else:
        model_size = model_name
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    
    print(f"\n[Opción 2] Iniciando Faster-Whisper en {device.upper()} ({compute_type})...")
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    
    print("[Opción 2] Transcribiendo (CTranslate2)...")
    segments, info = model.transcribe(
        str(audio_path),
        language=language,
        beam_size=5,
        word_timestamps=True
    )
    return list(segments)

def save_srt(segments, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = format_timestamp(seg.start)
            end = format_timestamp(seg.end)
            f.write(f"{i}\n{start} --> {end}\n{seg.text.strip()}\n\n")
    print(f"✅ Subtítulo generado: {output_path.name}")

def main():
    if len(sys.argv) < 2:
        print("Uso: python generate_faster_whisper.py <URL> [modelo] [idioma]")
        sys.exit(1)
        
    check_requirements()
    
    url = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "large-v3"
    language = sys.argv[3] if len(sys.argv) > 3 else "en"
    
    out_dir = Path.cwd()
    video = download_video(url, out_dir)
    audio = extract_audio(video, out_dir)
    try:
        segments = transcribe(audio, model_name, language)
        save_srt(segments, out_dir / f"{video.stem}.srt")
    finally:
        if audio.exists():
            audio.unlink()

if __name__ == "__main__":
    main()
