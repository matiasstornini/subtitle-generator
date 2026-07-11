#!/usr/bin/env python3
"""
Opción 5: Vosk (Motor Offline No-Whisper basado en Kaldi)
======================================================
Usa Vosk, un motor de reconocimiento de voz completamente alternativo
que no requiere PyTorch ni CUDA pesado. Está basado en Kaldi.
Vosk es extremadamente preciso en la sincronización temporal porque
está diseñado para transcripciones en tiempo real con alineación fonética.
Descarga y cachea su propio modelo liviano automáticamente.
"""
import os
import sys
import json
import subprocess
from pathlib import Path
import yt_dlp

def check_requirements():
    try:
        import vosk
    except ImportError:
        print("Instalando vosk...")
        subprocess.run([sys.executable, "-m", "pip", "install", "vosk"], check=True)

def download_video(url, output_dir):
    print("\n[Opción 5] Descargando video con yt-dlp...")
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
    print("\n[Opción 5] Extrayendo audio con FFmpeg + Resync...")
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

def transcribe(audio_path):
    import wave
    from vosk import Model, KaldiRecognizer
    
    print("\n[Opción 5] Cargando modelo Vosk para inglés...")
    model = Model(lang="en-us")
    
    wf = wave.open(str(audio_path), "rb")
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
        print("❌ Error: Formato de audio incompatible con Vosk")
        sys.exit(1)
        
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    
    print("[Opción 5] Transcribiendo con Vosk (Kaldi)...")
    results = []
    
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            part_result = json.loads(rec.Result())
            if "result" in part_result:
                results.extend(part_result["result"])
                
    final_result = json.loads(rec.FinalResult())
    if "result" in final_result:
        results.extend(final_result["result"])
        
    wf.close()
    return results

def build_srt(words, max_duration=3.0, max_words=8):
    segments = []
    current_segment = []
    start_time = None
    
    for word in words:
        w_text = word.get("word")
        w_start = word.get("start")
        w_end = word.get("end")
        
        if start_time is None:
            start_time = w_start
            
        current_segment.append(w_text)
        
        duration = w_end - start_time
        if len(current_segment) >= max_words or duration >= max_duration:
            segments.append({
                "start": start_time,
                "end": w_end,
                "text": " ".join(current_segment)
            })
            current_segment = []
            start_time = None
            
    if current_segment:
        segments.append({
            "start": start_time,
            "end": words[-1].get("end"),
            "text": " ".join(current_segment)
        })
        
    return segments

def save_srt(segments, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            start = format_timestamp(seg["start"])
            end = format_timestamp(seg["end"])
            f.write(f"{i}\n{start} --> {end}\n{seg['text']}\n\n")
    print(f"✅ Subtítulo generado: {output_path.name}")

def main():
    if len(sys.argv) < 2:
        print("Uso: python generate_vosk.py <URL>")
        sys.exit(1)
        
    check_requirements()
    
    url = sys.argv[1]
    
    out_dir = Path.cwd()
    video = download_video(url, out_dir)
    audio = extract_audio(video, out_dir)
    try:
        words = transcribe(audio)
        segments = build_srt(words)
        save_srt(segments, out_dir / f"{video.stem}.srt")
    finally:
        if audio.exists():
            audio.unlink()

if __name__ == "__main__":
    main()
