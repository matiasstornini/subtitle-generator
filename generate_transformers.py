#!/usr/bin/env python3
"""
Opción 4: HuggingFace Transformers Pipeline (ASR)
=================================================
Usa la biblioteca de HuggingFace `transformers` para cargar Whisper.
Es un codebase completamente diferente al de OpenAI Whisper.
El pipeline de ASR maneja el chunking de audio de manera interna y
estabiliza las marcas de tiempo usando algoritmos alternativos.
"""
import os
import sys
import subprocess
from pathlib import Path
import yt_dlp

def check_requirements():
    missing = []
    try:
        import transformers
    except ImportError:
        missing.append("transformers")
    try:
        import librosa
    except ImportError:
        missing.append("librosa")
        
    if missing:
        print(f"Instalando dependencias de HuggingFace: {missing}...")
        subprocess.run([sys.executable, "-m", "pip", "install"] + missing, check=True)

def download_video(url, output_dir):
    print("\n[Opción 4] Descargando video con yt-dlp...")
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
    print("\n[Opción 4] Extrayendo audio con FFmpeg + Resync...")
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
    import torch
    from transformers import pipeline
    
    device = 0 if torch.cuda.is_available() else -1
    print(f"\n[Opción 4] Cargando HuggingFace Pipeline ASR en {'CUDA' if device == 0 else 'CPU'}...")
    
    hf_model = "openai/whisper-large-v3-turbo" if model_name in ("turbo", "large-v3-turbo") else f"openai/whisper-{model_name}"
    
    pipe = pipeline(
        "automatic-speech-recognition",
        model=hf_model,
        chunk_length_s=30,
        device=device,
        return_timestamps=True
    )
    
    print("[Opción 4] Transcribiendo con HuggingFace...")
    import librosa
    audio_data, sr = librosa.load(str(audio_path), sr=16000)
    
    result = pipe(audio_data, generate_kwargs={"language": language})
    return result

def save_srt(result, output_path):
    chunks = result.get("chunks", [])
    
    with open(output_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks, 1):
            timestamp = chunk.get("timestamp")
            if not timestamp or timestamp[0] is None or timestamp[1] is None:
                start_sec = (i - 1) * 3.0
                end_sec = i * 3.0
            else:
                start_sec, end_sec = timestamp
                
            start = format_timestamp(start_sec)
            end = format_timestamp(end_sec)
            text = chunk.get("text", "").strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")
            
    print(f"✅ Subtítulo generado: {output_path.name}")

def main():
    if len(sys.argv) < 2:
        print("Uso: python generate_transformers.py <URL> [modelo] [idioma]")
        sys.exit(1)
        
    check_requirements()
    
    url = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "large-v3-turbo"
    language = sys.argv[3] if len(sys.argv) > 3 else "english"
    
    out_dir = Path.cwd()
    video = download_video(url, out_dir)
    audio = extract_audio(video, out_dir)
    try:
        result = transcribe(audio, model_name, language)
        save_srt(result, out_dir / f"{video.stem}.srt")
    finally:
        if audio.exists():
            audio.unlink()

if __name__ == "__main__":
    main()
