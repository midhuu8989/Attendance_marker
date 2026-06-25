"""
Voice-Assisted Attendance Marking — Streamlit App
--------------------------------------------------
How it works:
  1. We keep dummy student data (roll number + name), everyone Present by default.
  2. Teacher records audio reading out the ABSENTEES, e.g.:
        "Roll number 3 Aisha Khan, roll number 7 Rahul Verma, eleven Sneha Iyer"
  3. We transcribe the audio with a Hugging Face Whisper model.
  4. We fuzzy-match the transcript against names AND extract spoken roll numbers,
     then mark the matched students as ABSENT.
  5. Teacher reviews/overrides and exports a CSV.

ASR model used: openai/whisper-base.en  (swap for whisper-small.en for more accuracy)
"""

import io
import re

import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(page_title="Voice Attendance", page_icon="🎙️", layout="centered")
st.title("🎙️ Voice-Assisted Attendance")
st.caption("Read out the absentees (roll number + name). The app marks them automatically.")


# ----------------------------------------------------------------------
# Dummy student data  (replace with your real roster / a CSV upload)
# ----------------------------------------------------------------------
DUMMY_STUDENTS = [
    {"roll_no": 1,  "name": "Aarav Sharma"},
    {"roll_no": 2,  "name": "Diya Patel"},
    {"roll_no": 3,  "name": "Aisha Khan"},
    {"roll_no": 4,  "name": "Vivaan Reddy"},
    {"roll_no": 5,  "name": "Ananya Nair"},
    {"roll_no": 6,  "name": "Kabir Singh"},
    {"roll_no": 7,  "name": "Rahul Verma"},
    {"roll_no": 8,  "name": "Ishita Gupta"},
    {"roll_no": 9,  "name": "Arjun Mehta"},
    {"roll_no": 10, "name": "Priya Joshi"},
    {"roll_no": 11, "name": "Sneha Iyer"},
    {"roll_no": 12, "name": "Rohan Das"},
]

# Session state holds the live attendance table so it survives reruns.
if "attendance" not in st.session_state:
    st.session_state.attendance = pd.DataFrame(DUMMY_STUDENTS)
    st.session_state.attendance["status"] = "Present"


# ----------------------------------------------------------------------
# Load the Hugging Face ASR model (cached so it loads once)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the Whisper speech model…")
def load_asr():
    from transformers import pipeline
    import torch
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-base.en",   # try "openai/whisper-small.en" for better accuracy
        device=device,
    )


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
}


def transcribe(audio_bytes: bytes) -> str:
    """Run the audio bytes through Whisper and return lowercase text."""
    import soundfile as sf
    data, samplerate = sf.read(io.BytesIO(audio_bytes))
    # Whisper wants mono; average channels if stereo.
    if data.ndim > 1:
        data = data.mean(axis=1)
    asr = load_asr()
    result = asr({"array": data, "sampling_rate": samplerate})
    return result["text"].strip().lower()


def extract_roll_numbers(text: str) -> set[int]:
    """Pull both digit ('5') and word ('five') roll numbers from the text."""
    nums = set(int(n) for n in re.findall(r"\d+", text))
    for word, val in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\b", text):
            nums.add(val)
    return nums


def match_students(transcript: str, df: pd.DataFrame, name_threshold: int = 80):
    """
    Decide which students are absent.
    A student is matched if:
      - their roll number was spoken, OR
      - their name fuzzy-matches part of the transcript above threshold.
    Returns a list of dicts with the reason + score (for review).
    """
    from rapidfuzz import fuzz

    spoken_rolls = extract_roll_numbers(transcript)
    matched = []

    for _, row in df.iterrows():
        reasons = []
        score = 0

        # 1) roll-number match
        if row["roll_no"] in spoken_rolls:
            reasons.append(f"roll #{row['roll_no']}")
            score = max(score, 100)

        # 2) fuzzy name match — slide the full name over the transcript
        name = row["name"].lower()
        name_score = fuzz.partial_ratio(name, transcript)
        if name_score >= name_threshold:
            reasons.append(f"name ~{int(name_score)}%")
            score = max(score, name_score)

        if reasons:
            matched.append(
                {"roll_no": row["roll_no"], "name": row["name"],
                 "score": int(score), "why": ", ".join(reasons)}
            )
    return matched


# ----------------------------------------------------------------------
# UI — record / upload audio
# ----------------------------------------------------------------------
st.subheader("1. Record the absentees")

audio_value = st.audio_input("Tap to record, then speak the absentees")

with st.expander("…or upload an audio file instead"):
    uploaded = st.file_uploader("WAV / MP3 / M4A", type=["wav", "mp3", "m4a", "flac"])

threshold = st.slider(
    "Name match strictness (higher = fewer false matches)",
    min_value=60, max_value=95, value=80,
)

audio_source = audio_value or uploaded

if audio_source is not None and st.button("🔎 Transcribe & detect absentees", type="primary"):
    audio_bytes = audio_source.read()
    with st.spinner("Transcribing…"):
        transcript = transcribe(audio_bytes)
    st.session_state.transcript = transcript
    st.session_state.candidates = match_students(
        transcript, st.session_state.attendance, threshold
    )

# ----------------------------------------------------------------------
# Show transcript + detected absentees for confirmation
# ----------------------------------------------------------------------
if "transcript" in st.session_state:
    st.subheader("2. Review what was heard")
    st.info(f"**Transcript:** {st.session_state.transcript or '(nothing detected)'}")

    candidates = st.session_state.get("candidates", [])
    if candidates:
        st.write("Detected absentees (uncheck any that are wrong):")
        confirmed = []
        for c in candidates:
            label = f"#{c['roll_no']} — {c['name']}  ·  match: {c['score']}%  ({c['why']})"
            if st.checkbox(label, value=True, key=f"cand_{c['roll_no']}"):
                confirmed.append(c["roll_no"])

        if st.button("✅ Apply — mark these as Absent"):
            df = st.session_state.attendance
            df["status"] = "Present"
            df.loc[df["roll_no"].isin(confirmed), "status"] = "Absent"
            st.session_state.attendance = df
            st.success(f"Marked {len(confirmed)} student(s) absent.")
    else:
        st.warning("No students matched. Try speaking roll numbers clearly, or lower the strictness.")

# ----------------------------------------------------------------------
# Attendance table + manual override + export
# ----------------------------------------------------------------------
st.subheader("3. Attendance sheet")

edited = st.data_editor(
    st.session_state.attendance,
    column_config={
        "roll_no": st.column_config.NumberColumn("Roll No", disabled=True),
        "name": st.column_config.TextColumn("Name", disabled=True),
        "status": st.column_config.SelectboxColumn(
            "Status", options=["Present", "Absent"], required=True
        ),
    },
    hide_index=True,
    use_container_width=True,
)
st.session_state.attendance = edited

present = (edited["status"] == "Present").sum()
absent = (edited["status"] == "Absent").sum()
col1, col2 = st.columns(2)
col1.metric("Present", present)
col2.metric("Absent", absent)

st.download_button(
    "⬇️ Download attendance CSV",
    edited.to_csv(index=False).encode("utf-8"),
    file_name="attendance.csv",
    mime="text/csv",
)
