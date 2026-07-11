# 🎬 Alternativas de Generación de Subtítulos

Si un motor de transcripción o descarga falla debido a codificación corrupta, delay de streaming, o caída de frames, acá tenés **5 alternativas completamente independientes** con distintas arquitecturas, librerías de transcripción y optimizaciones de sincronización.

Todas descargan el video con la API nativa de `yt-dlp` (priorizando formatos combinados) y resincronizan dinámicamente las pistas de audio con `ffmpeg` para evitar desajustes físicos.

---

## Comparativa de las 5 Alternativas

| Opción | Script | Motor de Voz | Ventaja Principal | Ideal Para |
| :--- | :--- | :--- | :--- | :--- |
| **1** | [generate_whisper_standard.py](file:///C:/Users/Matias%20Stornini/.gemini/antigravity-ide/scratch/subtitle_generator/generate_whisper_standard.py) | OpenAI Whisper | Alineación nativa a nivel palabra (`word_timestamps`) | Uso general con GPU RTX / M4 |
| **2** | [generate_faster_whisper.py](file:///C:/Users/Matias%20Stornini/.gemini/antigravity-ide/scratch/subtitle_generator/generate_faster_whisper.py) | CTranslate2 (C++) | 4 veces más rápido, consume la mitad de VRAM, evita bucles de repetición | Si el script normal se cuelga o es lento |
| **3** | [generate_stable_ts.py](file:///C:/Users/Matias%20Stornini/.gemini/antigravity-ide/scratch/subtitle_generator/generate_stable_ts.py) | Stable-Whisper | Utiliza detección de voz (VAD) para forzar los subtítulos a cortar con el silencio | Corregir cualquier desincronización de tiempos |
| **4** | [generate_transformers.py](file:///C:/Users/Matias%20Stornini/.gemini/antigravity-ide/scratch/subtitle_generator/generate_transformers.py) | HuggingFace Pipeline | Ejecución en sandbox independiente de la librería oficial | Evitar bugs de dependencias de OpenAI |
| **5** | [generate_vosk.py](file:///C:/Users/Matias%20Stornini/.gemini/antigravity-ide/scratch/subtitle_generator/generate_vosk.py) | Vosk (Kaldi API) | **No usa PyTorch ni Whisper**. Extremadamente preciso en tiempos fonéticos | Alternativa 100% libre de ecosistemas Whisper |

---

## Instrucciones de Ejecución

### Opción 1: Whisper Estándar con Alineación a nivel de Palabra
```bash
python generate_whisper_standard.py "URL_DEL_CAP" turbo en
```

### Opción 2: Faster-Whisper (CTranslate2 en C++)
*Requiere `pip install faster-whisper`* (se auto-instala al correr el script).
```bash
python generate_faster_whisper.py "URL_DEL_CAP" large-v3-turbo en
```

### Opción 3: Stable-Whisper (El más robusto contra desincronización)
*Requiere `pip install stable-ts`* (se auto-instala al correr el script).
```bash
python generate_stable_ts.py "URL_DEL_CAP" turbo en
```

### Opción 4: Hugging Face Transformers Pipeline
*Requiere `pip install transformers librosa`* (se auto-instala al correr el script).
```bash
python generate_transformers.py "URL_DEL_CAP" turbo en
```

### Opción 5: Vosk (Motor alternativo sin PyTorch)
*Requiere `pip install vosk`* (se auto-instala al correr el script). Descarga un modelo ligero de inglés la primera vez de forma automática.
```bash
python generate_vosk.py "URL_DEL_CAP"
```
