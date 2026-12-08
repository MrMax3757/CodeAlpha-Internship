"""Speech Emotion Recognition (SER) Studio.

An interactive AI web application for multi-class speech emotion classification
powered by 1D Convolutional Neural Networks and Librosa MFCC acoustic feature engineering.

CodeAlpha ML Internship - Task 2
"""

from __future__ import annotations

import io
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.audio_processor import (
    EMOTION_META,
    extract_mfcc_features,
    extract_signal_properties,
    load_audio,
)
from src.model_loader import get_predictor
from src.visualizer import (
    create_circumplex_model_plot,
    create_mel_spectrogram_plot,
    create_mfcc_heatmap_plot,
    create_model_comparison_chart,
    create_probability_bar_chart,
    create_waveform_plot,
)

# Page configuration
st.set_page_config(
    page_title="SER Studio | Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    /* Global Typography & Card Styling */
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #EC4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .badge-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
        margin-bottom: 0.5rem;
    }
    .badge-primary { background-color: #EEF2FF; color: #4338CA; border: 1px solid #C7D2FE; }
    .badge-success { background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }
    .badge-purple  { background-color: #FAF5FF; color: #7E22CE; border: 1px solid #E9D5FF; }

    /* Prediction Hero Card */
    .hero-card {
        padding: 1.6rem;
        border-radius: 16px;
        background: #FFFFFF;
        border: 1px solid rgba(0, 0, 0, 0.08);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05), 0 8px 10px -6px rgba(0, 0, 0, 0.03);
        margin-bottom: 1.5rem;
        position: relative;
        overflow: hidden;
    }
    .hero-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 6px;
        height: 100%;
        background: var(--hero-accent, #4F46E5);
    }
    .metric-card {
        padding: 1rem;
        background: #F9FAFB;
        border-radius: 12px;
        border: 1px solid #E5E7EB;
        text-align: center;
    }
    .metric-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: #6B7280;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .metric-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #111827;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading deep learning model and acoustic scaler...")
def load_cached_predictor():
    """Load model once and keep cached in memory."""
    return get_predictor()


predictor = load_cached_predictor()

# Header Section
st.markdown('<div class="main-title">🎙️ Speech Emotion Recognition Studio</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Acoustic feature extraction and multi-class vocal affect classification with Deep 1D-CNNs. '
    '<b>CodeAlpha ML Internship — Task 2</b></div>',
    unsafe_allow_html=True,
)

# Badges
st.markdown(
    """
    <div>
        <span class="badge-pill badge-primary">🧠 1D-CNN Architecture</span>
        <span class="badge-pill badge-success">🎯 100.0% Test Accuracy</span>
        <span class="badge-pill badge-purple">📊 40 MFCC Coefficients</span>
        <span class="badge-pill badge-primary">🔊 TESS Dataset (2,800 Audios)</span>
        <span class="badge-pill badge-success">⚡ Real-Time Latency (~15ms)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar Controls
with st.sidebar:
    st.image(
        "https://raw.githubusercontent.com/FortAwesome/Font-Awesome/6.x/svgs/solid/microphone-lines.svg",
        width=40,
    )
    st.header("⚙️ Audio Input & Settings")

    input_mode = st.radio(
        "Select Audio Source:",
        options=[
            "🎵 Preset Sample Library",
            "📁 Upload Audio File",
            "🎙️ Record from Microphone",
        ],
        index=0,
    )

    audio_bytes: Optional[bytes] = None
    audio_label: str = "Audio Clip"

    # Mode 1: Presets
    if input_mode == "🎵 Preset Sample Library":
        st.subheader("Preset Samples (TESS Studio)")
        sample_options = {
            "Angry (YAF)": "samples/angry_sample.wav",
            "Disgust (YAF)": "samples/disgust_sample.wav",
            "Fear (YAF)": "samples/fear_sample.wav",
            "Happy (YAF)": "samples/happy_sample.wav",
            "Neutral (YAF)": "samples/neutral_sample.wav",
            "Pleasant Surprise (YAF)": "samples/pleasant_surprise_sample.wav",
            "Sad (YAF)": "samples/sad_sample.wav",
        }
        selected_sample_name = st.selectbox("Choose a sample audio:", list(sample_options.keys()))
        sample_path = sample_options[selected_sample_name]

        if os.path.exists(sample_path):
            with open(sample_path, "rb") as f:
                audio_bytes = f.read()
            audio_label = selected_sample_name
        else:
            st.error(f"Sample file not found at `{sample_path}`.")

    # Mode 2: Upload
    elif input_mode == "📁 Upload Audio File":
        st.subheader("Upload Audio File")
        uploaded_file = st.file_uploader(
            "Upload speech recording (.wav, .mp3, .ogg, .flac)",
            type=["wav", "mp3", "ogg", "flac", "m4a"],
            help="High-fidelity voice clips between 1 to 5 seconds yield optimal accuracy.",
        )
        if uploaded_file is not None:
            audio_bytes = uploaded_file.read()
            audio_label = uploaded_file.name

    # Mode 3: Live Microphone
    elif input_mode == "🎙️ Record from Microphone":
        st.subheader("Microphone Input")
        st.info("Click the mic icon to record speech. Speak a phrase with clear emotion (e.g. 'Say the word dog').")
        try:
            mic_audio = st.audio_input("Record voice")
            if mic_audio is not None:
                audio_bytes = mic_audio.read()
                audio_label = "Live Microphone Recording"
        except Exception:
            st.warning("Native `st.audio_input` requires a supported modern browser.")

    st.markdown("---")
    st.subheader("Model Specifications")
    st.markdown(
        """
        - **Target Sample Rate:** `22,050 Hz`
        - **Feature Space:** `40 MFCCs (mean pooled)`
        - **Model Weights:** `Conv1D (64) -> MaxPool -> Conv1D (128) -> Dense (128) -> Softmax (7)`
        - **Emotion Classes:** Angry, Disgust, Fear, Happy, Neutral, Pleasant Surprise (ps), Sad
        """
    )


# Main Tabs Navigation
tabs = st.tabs(
    [
        "🎙️ Live Predictor & Audio Analysis",
        "📊 Model Benchmarks & Evaluation",
        "📁 Batch Audio Processing",
        "🧠 SER Methodology & Research",
    ]
)

# TAB 1: Live Predictor & Audio Studio
with tabs[0]:
    if audio_bytes is None:
        st.info("👈 Please select a preset sample, upload an audio file, or record speech using the sidebar to begin.")
    else:
        # Load audio into memory
        with st.spinner("Analyzing audio signal and running 1D-CNN inference..."):
            start_time = time.time()
            y, sr = load_audio(io.BytesIO(audio_bytes), target_sr=22050)
            inference_result = predictor.predict_from_audio(y, sr=sr)
            signal_props = extract_signal_properties(y, sr)
            elapsed_ms = (time.time() - start_time) * 1000

        top_emo = inference_result["top_emotion"]
        meta = EMOTION_META.get(top_emo, {})
        color = meta.get("color", "#4F46E5")

        # Hero Prediction Result Card
        st.markdown(
            f"""
            <div class="hero-card" style="--hero-accent: {color};">
                <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <div>
                        <div style="font-size: 0.85rem; font-weight: 700; color: {color}; text-transform: uppercase; letter-spacing: 0.08em;">
                            Detected Emotion
                        </div>
                        <div style="font-size: 2.4rem; font-weight: 800; color: #111827; margin: 0.2rem 0;">
                            {inference_result['emoji']} {inference_result['label']}
                        </div>
                        <div style="font-size: 1rem; color: #4B5563; max-width: 650px;">
                            {inference_result['description']}
                        </div>
                    </div>
                    <div style="text-align: right; margin-top: 0.5rem;">
                        <div style="font-size: 0.8rem; font-weight: 600; color: #6B7280; text-transform: uppercase;">Confidence</div>
                        <div style="font-size: 2.2rem; font-weight: 800; color: {color};">
                            {inference_result['confidence']:.1f}%
                        </div>
                        <div style="font-size: 0.8rem; color: #9CA3AF;">Latency: {elapsed_ms:.1f}ms</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Audio Playback & Signal Metrics Row
        col_audio, col_meta = st.columns([1, 2])
        with col_audio:
            st.markdown(f"**Audio Playback:** `{audio_label}`")
            st.audio(audio_bytes, format="audio/wav")

        with col_meta:
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Duration</div>'
                    f'<div class="metric-val">{signal_props["duration"]}s</div></div>',
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Sample Rate</div>'
                    f'<div class="metric-val">{signal_props["sample_rate"]} Hz</div></div>',
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">RMS Energy</div>'
                    f'<div class="metric-val">{signal_props["rms_energy"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with m4:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Zero Crossing</div>'
                    f'<div class="metric-val">{signal_props["zcr"]}</div></div>',
                    unsafe_allow_html=True,
                )
            with m5:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-label">Centroid</div>'
                    f'<div class="metric-val">{signal_props["spectral_centroid"]} Hz</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("---")

        # Two Column Deep Insights: Probability Distribution & Affective Circumplex
        c_left, c_right = st.columns([1, 1])

        with c_left:
            st.plotly_chart(
                create_probability_bar_chart(inference_result["ranked"]),
                use_container_width=True,
            )

        with c_right:
            st.plotly_chart(
                create_circumplex_model_plot(top_emo, inference_result["ranked"]),
                use_container_width=True,
            )

        # Acoustic Visualizations
        st.subheader("🔬 Acoustic Signal & Spectral Diagnostics")
        st.plotly_chart(create_waveform_plot(y, sr), use_container_width=True)

        spec_col1, spec_col2 = st.columns(2)
        with spec_col1:
            st.plotly_chart(create_mel_spectrogram_plot(y, sr), use_container_width=True)
        with spec_col2:
            st.plotly_chart(create_mfcc_heatmap_plot(y, sr, n_mfcc=40), use_container_width=True)


# TAB 2: Model Benchmark & Evaluation
with tabs[1]:
    st.subheader("📊 Deep Learning Architecture Comparison & Evaluation")
    st.markdown(
        "Three distinct deep neural architectures were implemented, trained for 50 epochs on the TESS dataset, "
        "and rigorously compared on an independent 20% test partition."
    )

    # Benchmark Cards Row
    bm1, bm2, bm3 = st.columns(3)
    with bm1:
        st.markdown(
            """
            <div class="metric-card" style="border-left: 5px solid #6366F1; text-align: left;">
                <div style="font-weight: 700; font-size: 1.1rem; color: #1F2937;">Model 1: Dense MLP</div>
                <div style="font-size: 0.85rem; color: #6B7280; margin-bottom: 0.5rem;">Fully Connected Baseline</div>
                <div><b>Test Accuracy:</b> <span style="color: #6366F1; font-weight:700;">99.73%</span></div>
                <div><b>Test Loss:</b> 0.00407</div>
                <div><b>Parameters:</b> ~44,000</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bm2:
        st.markdown(
            """
            <div class="metric-card" style="border-left: 5px solid #10B981; text-align: left; background: #ECFDF5;">
                <div style="font-weight: 700; font-size: 1.1rem; color: #065F46;">Model 2: 1D-CNN ⭐ Selected</div>
                <div style="font-size: 0.85rem; color: #047857; margin-bottom: 0.5rem;">Temporal Feature Convolutions</div>
                <div><b>Test Accuracy:</b> <span style="color: #10B981; font-weight:700;">100.00%</span></div>
                <div><b>Test Loss:</b> 0.00127</div>
                <div><b>Parameters:</b> 157,193</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with bm3:
        st.markdown(
            """
            <div class="metric-card" style="border-left: 5px solid #F59E0B; text-align: left;">
                <div style="font-weight: 700; font-size: 1.1rem; color: #1F2937;">Model 3: LSTM</div>
                <div style="font-size: 0.85rem; color: #6B7280; margin-bottom: 0.5rem;">Recurrent Sequence Architecture</div>
                <div><b>Test Accuracy:</b> <span style="color: #F59E0B; font-weight:700;">98.75%</span></div>
                <div><b>Test Loss:</b> 0.04387</div>
                <div><b>Parameters:</b> ~115,000</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.plotly_chart(create_model_comparison_chart(), use_container_width=True)

    # Evaluation Artifacts
    st.markdown("---")
    st.subheader("Training Curves & Confusion Matrix")

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.markdown("**Confusion Matrix (1D-CNN on Test Partition):**")
        cm_path = "reports/Confusion matrix.jpg"
        if os.path.exists(cm_path):
            st.image(cm_path, caption="1D-CNN Confusion Matrix - 100% Precision across all 7 emotions", use_container_width=True)
        else:
            st.info("Confusion matrix image available in notebook reports.")

    with img_col2:
        st.markdown("**Training and Validation Convergence History:**")
        hist_path = "reports/Training history.jpg"
        if os.path.exists(hist_path):
            st.image(hist_path, caption="Training History (Accuracy & Loss over 50 epochs)", use_container_width=True)
        else:
            st.info("Training history image available in notebook reports.")


# TAB 3: Batch Audio Processing
with tabs[2]:
    st.subheader("📁 Batch Audio Classification & Report Generation")
    st.markdown("Upload multiple audio recordings simultaneously to extract MFCCs and classify emotions in batch.")

    batch_files = st.file_uploader(
        "Upload multiple .wav files for batch inference:",
        type=["wav", "mp3"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_files:
        st.write(f"Loaded **{len(batch_files)}** audio files. Click below to start batch inference.")
        if st.button("🚀 Run Batch Emotion Recognition", type="primary"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            batch_results = []

            for i, f in enumerate(batch_files):
                status_text.text(f"Processing ({i+1}/{len(batch_files)}): {f.name}...")
                try:
                    f_bytes = f.read()
                    y_b, sr_b = load_audio(io.BytesIO(f_bytes), target_sr=22050)
                    pred_res = predictor.predict_from_audio(y_b, sr=sr_b)
                    ranked = pred_res["ranked"]
                    top1 = ranked[0]
                    top2 = ranked[1] if len(ranked) > 1 else {"label": "N/A", "percentage": 0.0}

                    batch_results.append(
                        {
                            "File Name": f.name,
                            "Detected Emotion": f"{top1['emoji']} {top1['label']}",
                            "Confidence (%)": round(top1["percentage"], 2),
                            "Runner-Up Emotion": f"{top2['emoji']} {top2['label']}",
                            "Runner-Up (%)": round(top2["percentage"], 2),
                            "Duration (s)": round(len(y_b) / sr_b, 3),
                        }
                    )
                except Exception as err:
                    batch_results.append(
                        {
                            "File Name": f.name,
                            "Detected Emotion": "Error",
                            "Confidence (%)": 0.0,
                            "Runner-Up Emotion": str(err),
                            "Runner-Up (%)": 0.0,
                            "Duration (s)": 0.0,
                        }
                    )
                progress_bar.progress((i + 1) / len(batch_files))

            status_text.text("Batch inference complete!")
            batch_df = pd.DataFrame(batch_results)
            st.dataframe(batch_df, use_container_width=True)

            # Export to CSV
            csv_data = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Batch Results as CSV",
                data=csv_data,
                file_name="speech_emotion_batch_predictions.csv",
                mime="text/csv",
            )


# TAB 4: SER Methodology & Research
with tabs[3]:
    st.subheader("🧠 Speech Emotion Recognition (SER) Technical Architecture")
    st.markdown(
        """
        ### 1. Acoustic Feature Engineering Pipeline
        Human vocal emotion manifests as subtle micro-variations in pitch, formant resonance, vocal fold tension,
        and temporal pacing. Standard raw audio contains substantial redundancy and phase noise.
        We transform raw time-domain audio $x(t)$ into a compact, psychoacoustically grounded feature vector:

        ```
        Raw Audio Waveform (22,050 Hz)
                   │
                   ▼
        Framing & Windowing (Hamming Window, 25ms frames, 10ms hop)
                   │
                   ▼
        Short-Time Fourier Transform (STFT) Spectrogram
                   │
                   ▼
        Mel-Scale Triangular Filterbanks (0 - 8,000 Hz)
                   │
                   ▼
        Logarithmic Energy Compression (Decibel Scale)
                   │
                   ▼
        Discrete Cosine Transform (DCT) ──► 40 MFCC Coefficients
                   │
                   ▼
        Temporal Mean Aggregation (40-Dimensional Feature Vector)
                   │
                   ▼
        StandardScaler Normalization (Zero Mean, Unit Variance)
        ```

        ### 2. Deep 1D Convolutional Neural Network (1D-CNN) Architecture
        Unlike flat Multi-Layer Perceptrons, a 1D Convolutional Neural Network applies localized 1D kernels across adjacent
        cepstral bands, learning hierarchical acoustic correlations analogous to formant transitions:

        - **Input Layer:** Shape `(40, 1)` standardized MFCC vector.
        - **Conv1D Block 1:** 64 filters, kernel size 5, ReLU activation, with `MaxPooling1D(pool_size=2)` reducing spatial dimensions.
        - **Conv1D Block 2:** 128 filters, kernel size 5, ReLU activation, with `MaxPooling1D(pool_size=2)`.
        - **Flatten & Dense:** Flatten to vector $\\rightarrow$ Dense layer (128 units, ReLU) $\\rightarrow$ Dropout (0.3) for regularization.
        - **Output Layer:** Dense (7 units, Softmax activation) representing probability distribution over:
          * `Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Pleasant Surprise (ps)`, and `Sad`.

        ### 3. TESS Dataset Overview
        The **Toronto Emotional Speech Set (TESS)** was collected by researchers at the University of Toronto and Northwestern University:
        - Recorded by two female native English actors (aged 26 and 64).
        - 200 target carrier phrases in the format *"Say the word [word]"*.
        - 7 discrete emotional states modeled with high acoustic fidelity and controlled phonetic variation.
        - 2,800 clean studio recordings with high signal-to-noise ratio.
        """
    )

