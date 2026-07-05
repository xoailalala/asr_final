import os
import re
import json
import tempfile
import subprocess
import traceback

from flask import Flask, render_template, request, jsonify
import torch
import librosa
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from dotenv import load_dotenv
from openai import OpenAI
import imageio_ffmpeg

load_dotenv()

app = Flask(__name__)

# --- CONFIGURATION ---
MODEL_PATH = "asr_model/models/checkpoints/phowhisper-vivos-vi/lr_1e-05/best_model"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- INIT LLM CLIENT (GROQ) ---
llm_client = None
if os.getenv("GROQ_API_KEY"):
    llm_client = OpenAI(
        base_url="https://api.groq.com/openai/v1",
        api_key=os.getenv("GROQ_API_KEY"),
    )

# --- LOAD MODEL GLOBALLY ---
print(f"Loading PhoWhisper model from {MODEL_PATH} on {DEVICE}...")
if os.path.exists(MODEL_PATH):
    processor = WhisperProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH, local_files_only=True)
    model.to(DEVICE)
    model.eval()
    print("Model loaded successfully!")
else:
    print(f"ERROR: Model path '{MODEL_PATH}' not found.")
    processor = None
    model = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/transcribe', methods=['POST'])
def transcribe():
    if model is None or processor is None:
        return jsonify({"error": "AI Model is not loaded on the server."}), 500

    if llm_client is None:
        return jsonify({"error": "GROQ_API_KEY is not set. Please set it in .env file."}), 500

    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided."}), 400

    audio_file = request.files['audio']
    audio_bytes = audio_file.read()

    temp_input_path = None
    temp_wav_path = None

    try:
        # 1. Ghi audio nhận được vào file tạm
        suffix = ".webm"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            f.write(audio_bytes)
            temp_input_path = f.name

        # 2. Convert sang WAV 16kHz mono bằng imageio_ffmpeg
        temp_wav_path = temp_input_path + ".wav"
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", temp_input_path, "-ar", "16000", "-ac", "1", temp_wav_path],
            check=True,
            capture_output=True
        )

        # 3. Load WAV bằng librosa
        samples, _ = librosa.load(temp_wav_path, sr=16000, mono=True)

        # 4. Chạy PhoWhisper ASR
        input_features = processor(
            samples, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(DEVICE)

        with torch.no_grad():
            predicted_ids = model.generate(input_features, language="vi", task="transcribe")

        transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
        print(f"[ASR] Transcribed: {transcription}")

        # 5. Gửi sang LLM để parse ô cờ
        system_prompt = """You are an elite chess move parser specialized in Vietnamese phonetic mis-transcriptions.
An ASR model has transcribed a user's voice command, but it contains severe phonetic errors due to dialect and noise.
Your task is to deduce the intended 'from' (source) and 'to' (target) squares.

### Phonetic Mapping Rules:
1. Columns (a-h):
   - a: a
   - b: bi, bê
   - c: xe, xê
   - d: đê, đ, đề, dê
   - e: e, em
   - f: ép, ét
   - g: giê, gò, gờ
   - h: hát, hờ
2. Rows (1-8):
   - 1: một
   - 2: hai, hà
   - 3: ba, bà
   - 4: bốn
   - 5: năm, nông
   - 6: sáu
   - 7: bảy
   - 8: tám
3. Filler/Action words ("to", "move to", "up"):
   - đến, lên, tới, niên, lim, vờ, đi

### Examples:
- "xe hai xe bốn" -> source: c2, target: c4
- "bi hà bi bà" -> source: b2, target: b3
- "gò hai lim vờ ba" -> source: g2, target: g3
- "em hai nên e ba" -> source: e2, target: e3

### Output format:
Think step-by-step in a <think> block, then output ONLY a JSON object:
<think>
[Your reasoning here]
</think>
{"source": "b2", "target": "b3"}
If completely invalid, return {"source": "", "target": ""}.
"""

        completion = llm_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcription}
            ],
            temperature=0,
            max_tokens=1024
        )

        llm_response = completion.choices[0].message.content.strip()
        print(f"[LLM] Raw response: {llm_response}")

        match = re.search(r'\{.*?\}', llm_response, re.DOTALL)
        parsed_json = json.loads(match.group(0)) if match else {"source": "", "target": ""}

        return jsonify({
            "transcript": transcription,
            "source": parsed_json.get("source", ""),
            "target": parsed_json.get("target", "")
        })

    except subprocess.CalledProcessError as e:
        print(f"[FFmpeg Error] {e.stderr.decode()}")
        return jsonify({"error": "Audio conversion failed. Check FFmpeg."}), 500

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

    finally:
        if temp_input_path and os.path.exists(temp_input_path):
            os.remove(temp_input_path)
        if temp_wav_path and os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)


if __name__ == '__main__':
    app.run(debug=True, port=5000)