# tone_gui.py
# Place this file in the same folder as your backend file (save your backend as backend.py).
# The GUI imports backend.preprocess_audio and backend.compare_segmentally.
# It persists last-used paths in tone_gui_config.json.

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import json
import os
import shutil
import subprocess
from datetime import datetime

# Try to import the user's backend module (the file containing the code you pasted).
# Save that file as backend.py in the same directory as this GUI.
try:
    import test as backend
except Exception as e:
    backend = None
    IMPORT_ERROR = e

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "tone_gui_config.json")


def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    # default keys
    return {
        "workspace": os.path.abspath("."),
        "mfa_path": "",
        "dict_path": "",
        "acoustic_path": "",
        "reference_audio": "",
        "student_audio": "",
        "transcript_path": ""
    }


def save_config(cfg):
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        append_log(f"[!] Could not save config: {e}")


# -------- UI helper functions --------
def append_log(msg: str):
    ts = datetime.now().strftime("[%H:%M:%S]")
    log_box.configure(state="normal")
    log_box.insert(tk.END, f"{ts} {msg}\n")
    log_box.see(tk.END)
    log_box.configure(state="disabled")


def browse_file(entry_var_key):
    key = entry_var_key
    if key in ("workspace",):
        sel = filedialog.askdirectory()
    else:
        sel = filedialog.askopenfilename()
    if sel:
        config[key] = sel
        entries[key].delete(0, tk.END)
        entries[key].insert(0, sel)
        save_config(config)


def clear_table():
    for row in seg_table.get_children():
        seg_table.delete(row)


def populate_table(rows):
    clear_table()
    for idx, (r_label, s_label, score) in enumerate(rows, start=1):
        seg_table.insert("", "end", values=(idx, r_label, s_label, f"{score:.2f}"))


def on_run():
    if backend is None:
        messagebox.showerror("Import Error", f"Could not import backend.py:\n{IMPORT_ERROR}")
        return

    # get paths
    ws = config["workspace"]
    mfa_path = config["mfa_path"]
    dict_path = config["dict_path"]
    acoustic_path = config["acoustic_path"]
    ref_audio = config["reference_audio"]
    stu_audio = config["student_audio"]

    # basic validation
    missing = []
    if not os.path.isdir(ws):
        missing.append("Workspace (folder)")
    for p, label in [(mfa_path, "MFA executable"), (dict_path, "Dictionary"), (acoustic_path, "Acoustic model"),
                     (ref_audio, "Reference audio"), (stu_audio, "Student audio"), (config["transcript_path"], "Transcript")]:
        if not os.path.isfile(p):
            missing.append(f"{label} (file)")
    if missing:
        messagebox.showwarning("Missing paths", "Please fill/select the following:\n\n" + "\n".join(missing))
        return

    # disable run button
    run_btn.config(state="disabled")
    threading.Thread(target=run_pipeline,
                     args=(ws, mfa_path, dict_path, acoustic_path, ref_audio, stu_audio),
                     daemon=True).start()


def run_pipeline(workspace, mfa_path, dict_path, acoustic_path, ref_audio, stu_audio):
    try:
        append_log("Starting pipeline...")
        # ensure workspace exists
        os.makedirs(workspace, exist_ok=True)

        # make a temp working subfolder to avoid touching other files
        run_folder = os.path.join(workspace, "gui_run")
        if os.path.exists(run_folder):
            # clear previous
            shutil.rmtree(run_folder)
        os.makedirs(run_folder, exist_ok=True)

        # Copy the specified audio files into run_folder
        ref_basename = os.path.basename(ref_audio)
        stu_basename = os.path.basename(stu_audio)
        ref_copy = os.path.join(run_folder, ref_basename)
        stu_copy = os.path.join(run_folder, stu_basename)
        shutil.copy2(ref_audio, ref_copy)
        shutil.copy2(stu_audio, stu_copy)
        append_log(f"Copied reference - {ref_copy}")
        append_log(f"Copied student  - {stu_copy}")

        # --- transcript section ---
        transcript_src = config["transcript_path"]
        if transcript_src and os.path.exists(transcript_src):
            transcript_copy = os.path.join(run_folder, os.path.basename(transcript_src))
            shutil.copy2(transcript_src, transcript_copy)

            # MFA expects .lab files with same base name as each .wav
            ref_lab = os.path.splitext(ref_copy)[0] + ".lab"
            stu_lab = os.path.splitext(stu_copy)[0] + ".lab"

            shutil.copy2(transcript_copy, ref_lab)
            shutil.copy2(transcript_copy, stu_lab)

            append_log(f"Copied transcript - {transcript_copy}")
            append_log(f"Duplicated as {os.path.basename(ref_lab)} and {os.path.basename(stu_lab)}")
        else:
            append_log("[Warning] No transcript file found in config or file missing.")
        # --- end transcript section ---

        # preprocess (uses backend.preprocess_audio)
        append_log("Preprocessing audio (backend.preprocess_audio)...")
        pre_dir = backend.preprocess_audio(run_folder, transcript=transcript_src, ref=ref_audio, stu=stu_audio)
        append_log(f"Preprocessing done. pre_dir={pre_dir}")

        # run MFA align (call MFA executable with user-supplied paths)
        aligned_dir = os.path.join(run_folder, "aligned")
        os.makedirs(aligned_dir, exist_ok=True)
        append_log(f"Running MFA: {mfa_path} align {pre_dir} {dict_path} {acoustic_path} {aligned_dir} --clean")
        try:
            proc = subprocess.run([mfa_path, "align", pre_dir, dict_path, acoustic_path, aligned_dir, "--clean"],
                                  check=True, capture_output=True, text=True)
            append_log("MFA align completed.")
            if proc.stdout:
                append_log(f"[MFA stdout] {proc.stdout.strip()}")
            if proc.stderr:
                append_log(f"[MFA stderr] {proc.stderr.strip()}")
        except subprocess.CalledProcessError as e:
            err = e.stderr.strip() if hasattr(e, "stderr") else str(e)
            append_log(f"[MFA failed] {err}")
            messagebox.showerror("MFA Error", f"MFA failed with error:\n{err}")
            return

        # build expected TextGrid paths (based on basenames)
        ref_grid = os.path.join(aligned_dir, os.path.splitext(ref_basename)[0] + ".TextGrid")
        stu_grid = os.path.join(aligned_dir, os.path.splitext(stu_basename)[0] + ".TextGrid")
        ref_preprocessed_audio = os.path.join(pre_dir, os.path.splitext(ref_basename)[0] + ".wav")
        stu_preprocessed_audio = os.path.join(pre_dir, os.path.splitext(stu_basename)[0] + ".wav")

        # check for TextGrids
        if not os.path.exists(ref_grid) or not os.path.exists(stu_grid):
            append_log("One or both TextGrid files are missing after MFA.")
            messagebox.showwarning("Missing TextGrids", f"Expected:\n{ref_grid}\n{stu_grid}\nbut one or both are missing.")
            return

        append_log("Running segmental comparison (backend.compare_segmentally)...")
        seg_scores, tone_avg, segm_avg = backend.compare_segmentally(ref_preprocessed_audio, stu_preprocessed_audio, ref_grid, stu_grid)
        append_log(f"Overall tone similarity: {tone_avg:.2f}%")
        overall_var.set(f"{tone_avg:.2f}%")
        # populate per-segment table
        populate_table(seg_scores)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(workspace, f"tone_report_{ts}.csv")
        rows = []
        for ref_label, stu_label, score in seg_scores:
            rows.append({
                "Reference": ref_basename,
                "Student": stu_basename,
                "Mandarin_Ref": ref_label,
                "Mandarin_Stu": stu_label,
                "Tone_Similarity_%": f"{score:.2f}"
            })
        import pandas as pd
        pd.DataFrame(rows).to_csv(report_path, index=False, encoding="utf-8-sig")
        append_log(f"Saved report to: {report_path}")

    except Exception as e:
        append_log(f"[Pipeline error] {e}")
        messagebox.showerror("Error", f"Pipeline failed: {e}")
    finally:
        run_btn.config(state="normal")
        append_log("Pipeline finished.")



# ---------- Build GUI ----------
root = tk.Tk()
root.title("GUI Test")
root.geometry("820x640")

config = load_config()

entries = {}

frame = ttk.Frame(root, padding=10)
frame.pack(fill="both", expand=True)

row = 0
def make_row(label_text, key, browse_type="file"):
    global row
    ttk.Label(frame, text=label_text).grid(row=row, column=0, sticky="w", pady=6)
    ent = ttk.Entry(frame, width=78)
    ent.grid(row=row, column=1, padx=6, sticky="w")
    ent.insert(0, config.get(key, ""))
    entries[key] = ent
    btn = ttk.Button(frame, text="Browse", width=10, command=lambda k=key: browse_file(k))
    btn.grid(row=row, column=2, padx=6)
    row += 1

make_row("Workspace folder (will create gui_run/ inside):", "workspace")
make_row("MFA executable (mfa.exe):", "mfa_path")
make_row("Dictionary (.dict):", "dict_path")
make_row("Acoustic model (.zip):", "acoustic_path")
make_row("Reference audio file:", "reference_audio")
make_row("Student audio file:", "student_audio")
make_row("Transcript (.txt):", "transcript_path")


# Wire entry updates to config saves
def on_entry_change(event, key):
    config[key] = entries[key].get().strip()
    save_config(config)

for k in entries:
    entries[k].bind("<FocusOut>", lambda e, key=k: on_entry_change(e, key))

# Run button & overall score
run_btn = ttk.Button(frame, text="Run Comparison", command=on_run)
run_btn.grid(row=row, column=1, pady=10)
row += 1

overall_label = ttk.Label(frame, text="Overall Tone Similarity:")
overall_label.grid(row=row, column=0, sticky="w", pady=6)
overall_var = tk.StringVar(value="—")
overall_value = ttk.Label(frame, textvariable=overall_var, font=("Helvetica", 12, "bold"))
overall_value.grid(row=row, column=1, sticky="w", pady=6)
row += 1

# segmental table
seg_frame = ttk.LabelFrame(frame, text="Segmental Scores (per phone)")
seg_frame.grid(row=row, column=0, columnspan=3, pady=8, sticky="nsew")
row += 1

cols = ("#", "RefPhone", "StuPhone", "ToneSim_%")
seg_table = ttk.Treeview(seg_frame, columns=cols, show="headings", height=12)
for c, w in zip(cols, (40, 200, 200, 120)):
    seg_table.heading(c, text=c)
    seg_table.column(c, width=w, anchor="center")
seg_table.pack(fill="both", expand=True, padx=6, pady=6)

# log box
log_frame = ttk.LabelFrame(frame, text="Logs")
log_frame.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=8)
row += 1
log_box = tk.Text(log_frame, height=10, wrap="word", state="disabled")
log_box.pack(fill="both", expand=True, padx=6, pady=6)

# load config into config var (ensure up-to-date) and entries reflect it
save_config(config)

# If backend import failed, show message in log
if backend is None:
    append_log(f"[!] Could not import backend.py: {IMPORT_ERROR}")
    append_log("Please save your backend script as backend.py in the same folder as this GUI.")
else:
    append_log("backend.py imported successfully.")

append_log("Ready. Pick files and press Run Comparison.")

import os
os.environ["PATH"] += os.pathsep + r"C:\Users\alexs\miniconda3\envs\aligner\Library\bin"

root.mainloop()