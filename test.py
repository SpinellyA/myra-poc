import os
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import pearsonr
from textgrid import TextGrid
import scipy.signal as signal
import noisereduce as nr
import subprocess


# Logs
def log(message: str):
    timestamp = datetime.now().strftime("[%H:%M:%S]")
    print(f"{timestamp} {message}")

# --- Band-pass filter (fixed, realistic range for human speech) ---
def bandpass_filter(y, sr, lowcut=80, highcut=7600, order=6):
    nyq = 0.5 * sr
    low = max(lowcut / nyq, 1e-5)
    high = min(highcut / nyq, 0.999)
    b, a = signal.butter(order, [low, high], btype='band')
    return signal.filtfilt(b, a, y)

# -------------------------------------------------------------
# 🔒 Safe transcript loading (UTF-8 → UTF-16 → GBK)
# -------------------------------------------------------------
def load_transcript(transcript_path):
    if not transcript_path or not os.path.isfile(transcript_path):
        return ""

    encodings = ["utf-8", "utf-16", "gbk", "utf-8-sig"]

    for enc in encodings:
        try:
            with open(transcript_path, "r", encoding=enc) as f:
                return f.read()
        except Exception:
            continue

    print(f"[WARN] Unable to decode transcript: {transcript_path}")
    return ""


# -------------------------------------------------------------
# ✍️ Helper: Write wav + duplicated transcript files
# -------------------------------------------------------------
def write_preprocessed_helper(out_path, y_norm, sr, transcript, ref, stu):
    # 1. Write the audio
    sf.write(out_path, y_norm, sr)

    # 2. Load transcript (safe decode)
    text = load_transcript(transcript)

    # 3. Output directory for transcript copies
    base_dir = os.path.dirname(out_path)

    # 4. Build filenames (stu.txt, ref.txt)
    stu_txt_path = os.path.join(
        base_dir,
        f"{os.path.splitext(os.path.basename(stu))[0]}.txt"
    )

    ref_txt_path = os.path.join(
        base_dir,
        f"{os.path.splitext(os.path.basename(ref))[0]}.txt"
    )

    # 5. Write both copies
    # Always write UTF-8 to keep it consistent for MFA
    with open(stu_txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    with open(ref_txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    return stu_txt_path, ref_txt_path


# --- Full preprocessing pipeline ---
def preprocess_audio(input_dir=".", target_sr=16000, transcript="", ref="", stu=""):
    """
    Preprocess all audio files in the directory.
    Steps:
      1. Load and resample to target_sr (default 16kHz)
      2. Convert to mono
      3. Apply noise reduction
      4. Trim leading/trailing silence (smart trimming)
      5. Apply band-pass filter (80–7600Hz)
      6. Normalize loudness
      7. Save to ./preprocessed/*.wav
    """
    pre_dir = os.path.join(input_dir, "preprocessed")
    os.makedirs(pre_dir, exist_ok=True)

    for file in os.listdir(input_dir):
        if not file.lower().endswith((".wav", ".mp3", ".flac")):
            continue

        path = os.path.join(input_dir, file)
        log(f"Processing {file}...")

        # 1. Load & resample
        y, sr = librosa.load(path, sr=target_sr, mono=True)

        # 2. Noise reduction (spectral gating)
        y_denoised = nr.reduce_noise(y=y, sr=sr, stationary=False)

        # 3. Smart silence trimming (energy-based)
        y_trimmed, idx = librosa.effects.trim(y_denoised, top_db=25)
        log(f"Trimmed silence: kept {len(y_trimmed)/len(y)*100:.1f}% of original duration")

        # 4. Band-pass filter for speech
        y_filtered = bandpass_filter(y_trimmed, sr)

        # 5. Normalize loudness
        y_norm = librosa.util.normalize(y_filtered)

        # 6. Save output
        out_name = os.path.splitext(file)[0] + ".wav"
        out_path = os.path.join(pre_dir, out_name)

        write_preprocessed_helper(out_path, y_norm, sr, transcript, ref, stu)
        log(f"Saved preprocessed: {out_path}")

    log(f"All done. Preprocessed files are in: {pre_dir}")
    return pre_dir

# Pitch extract
def extract_pitch(file_path):
    y, sr = librosa.load(file_path, sr=None)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    valid_pitches = pitches[magnitudes > np.median(magnitudes)]
    pitch_values = valid_pitches[valid_pitches > 0]
    return pitch_values

# Read textgrids
def read_textgrid(tg_path):
    grid = TextGrid.fromFile(tg_path)
    intervals = []
    for tier in grid.tiers:
        for interval in tier.intervals:
            label = interval.mark.strip()
            if label:
                intervals.append((interval.minTime, interval.maxTime, label))
    return intervals

# segmental comparison
def compare_segmentally(ref_audio, stu_audio, ref_grid, stu_grid):
    ref_pitch = extract_pitch(ref_audio)
    stu_pitch = extract_pitch(stu_audio)

    ref_intervals = read_textgrid(ref_grid)
    stu_intervals = read_textgrid(stu_grid)

    log(f"{os.path.basename(ref_grid)} -> {len(ref_intervals)} phones")
    log(f"{os.path.basename(stu_grid)} -> {len(stu_intervals)} phones")

    segment_scores = []
    for (r_start, r_end, r_label), (s_start, s_end, s_label) in zip(ref_intervals, stu_intervals):
        ref_slice = ref_pitch[int(r_start * 100): int(r_end * 100)]
        stu_slice = stu_pitch[int(s_start * 100): int(s_end * 100)]
        if len(ref_slice) == 0 or len(stu_slice) == 0:
            corr = 0
        else:
            try:
                corr, _ = pearsonr(ref_slice[:min(len(ref_slice), len(stu_slice))],
                                   stu_slice[:min(len(ref_slice), len(stu_slice))])
                corr = np.nan_to_num(corr)
            except Exception:
                corr = 0
        segment_scores.append((r_label, s_label, corr * 100))

    tone_avg = np.mean([s for _, _, s in segment_scores])
    segm_avg = tone_avg  # identical for now, can separate later
    return segment_scores, tone_avg, segm_avg

def run_mfa_alignment(folder_path, output_path):
    mfa_path = r"C:\Users\alexs\miniconda3\envs\aligner\Scripts\mfa.exe"
    dict_path = r"C:\Users\alexs\Documents\MFA\pretrained_models\dictionary\mandarin_taiwan_mfa.dict"
    acoustic_model_path = r"C:\Users\alexs\Documents\MFA\pretrained_models\acoustic\mandarin_mfa.zip"

    # --- 🔧 FIX: safely add Conda's Library/bin to PATH ---
    conda_prefix = os.environ.get("CONDA_PREFIX", r"C:\Users\alexs\miniconda3\envs\aligner")
    conda_bin = os.path.join(conda_prefix, "Library", "bin")
    os.environ["PATH"] += os.pathsep + conda_bin

    cmd = [
        mfa_path,
        "align",
        folder_path,
        dict_path,
        acoustic_model_path,
        output_path,
        "--clean"
    ]

    print(f"Running MFA alignment in {folder_path} ....")
    subprocess.run(cmd, check=True)


# technically main
def compare_all_audios(folder_path="."):
    pre_dir = preprocess_audio(folder_path)
    aligned_dir = os.path.join(folder_path, "aligned")
    os.makedirs(aligned_dir, exist_ok=True)
    
    run_mfa_alignment(pre_dir, aligned_dir)
    # Run MFA alignment externally before proceeding
    log("MFA alignment completed successfully.")
    audio_files = [f for f in os.listdir(pre_dir) if f.lower().endswith(".wav") or f.lower().endswith(".m4a")]
    log(f"Found {len(audio_files)} preprocessed files: {audio_files}")

    # Prepare output CSV
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    output_file = f"tone_report_{timestamp}.csv"

    rows = []
    for i in range(0, len(audio_files), 2):
        if i + 1 >= len(audio_files):
            break
        ref_file, stu_file = audio_files[i], audio_files[i + 1]
        log(f"\nComparing {ref_file} vs {stu_file} ...")

        ref_audio = os.path.join(pre_dir, ref_file)
        stu_audio = os.path.join(pre_dir, stu_file)
        ref_grid = os.path.join(aligned_dir, os.path.splitext(ref_file)[0] + ".TextGrid")
        stu_grid = os.path.join(aligned_dir, os.path.splitext(stu_file)[0] + ".TextGrid")

        if not os.path.exists(ref_grid) or not os.path.exists(stu_grid):
            log(f"Missing TextGrid for {ref_file} or {stu_file}, skipping.")
            continue

        try:
            seg_scores, tone_avg, segm_avg = compare_segmentally(ref_audio, stu_audio, ref_grid, stu_grid)
            log(f"Overall tone similarity: {tone_avg:.2f}%")

            for ref_label, stu_label, score in seg_scores:
                rows.append({
                    "Reference": ref_file,
                    "Student": stu_file,
                    "Mandarin_Ref": ref_label,
                    "Mandarin_Stu": stu_label,
                    "Tone_Similarity_%": f"{score:.2f}",
                })

        except Exception as e:
            log(f"Error comparing {ref_file} and {stu_file}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False, encoding="utf-8-sig")
    log(f"\nReport saved to: {output_file}")
    log(f"{len(rows)} comparisons logged.")

# --------------------------------------------------
# Run
# --------------------------------------------------
if __name__ == "__main__":
    compare_all_audios(folder_path=".")

## make custom dictionary -> only for that question.
