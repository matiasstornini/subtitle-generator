#!/usr/bin/env python3
"""
Opción 3: Stable-Whisper (stable-ts) + API Python
================================================
Usa stable-ts, un wrapper avanzado diseñado específicamente para resolver
el problema del "timestamp drift" (desincronización) de Whisper.
Alinea el texto usando VAD (detección de voz activa) y suprime silencios
para asegurar que las marcas de tiempo coincidan al milisegundo con la pantalla.
"""
import os
import sys
import subprocess
from pathlib import Path
import yt_dlp

def check_requirements():
    try:
        import stable_whisper
    except ImportError:
        print("Instalando stable-ts...")
        subprocess.run([sys.executable, "-m", "pip", "install", "stable-ts"], check=True)

def download_video(url, output_dir):
    print("\n[Opción 3] Descargando video con yt-dlp...")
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
    print("\n[Opción 3] Extrayendo audio con FFmpeg + Resync...")
    cmd = [
        "ffmpeg", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-af", "aresample=async=1", "-y", str(audio_path)
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return audio_path

def transcribe(audio_path, model_name, language):
    import stable_whisper
    import torch
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[Opción 3] Iniciando Stable-Whisper en {device.upper()}...")
    model = stable_whisper.load_model(model_name, device=device)
    
    print("[Opción 3] Transcribiendo y estabilizando marcas de tiempo...")
    result = model.transcribe(
        str(audio_path),
        language=language,
        fp16=(device == "cuda")
    )
    return result

def main():
    if len(sys.argv) < 2:
        print("Uso: python generate_stable_ts.py <URL> [modelo] [idioma]")
        sys.exit(1)
        
    check_requirements()
    
    url = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "turbo"
    language = sys.argv[3] if len(sys.argv) > 3 else "en"
    
    out_dir = Path.cwd()
    video = download_video(url, out_dir)
    audio = extract_audio(video, out_dir)
    try:
        result = transcribe(audio, model_name, language)
        srt_path = out_dir / f"{video.stem}.srt"
        result.to_srt_vtt(str(srt_path))
        print(f"✅ Subtítulo generado: {srt_path.name}")
    finally:
        if audio.exists():
            audio.unlink()

if __name__ == "__main__":
    main()
