"""Smart Recycling web prototype. Start with python -m streamlit run app.py."""
import hashlib
from pathlib import Path
     
import cv2
import numpy as np
import streamlit as st

from src.classifier import WasteClassifier, normalize
from src.detector import WasteDetector
from src.pipeline import process_frame
from src.presentation import available_models, category_counts, export_csv, TRAINED_CLASSES
from src.session_analytics import append_scan, export_history, scan_record, summarize, HISTORY_LIMIT

ROOT = Path(__file__).resolve().parent
RULES = ROOT / "configs/waste_rules.json"
st.set_page_config(page_title="Smart Recycling", page_icon="♻️", layout="wide")
st.markdown("""
<style>
.stMainBlockContainer, .block-container {padding-top: 2.5rem; padding-bottom: 2rem; max-width: 1440px;}
[data-testid="stSidebar"] {border-right: 1px solid #dce5df;}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {font-size: 1.25rem;}
[data-testid="stMetric"] {background: #f3f7f4; border: 1px solid #e1eae4; border-radius: 12px; padding: 14px;}
[data-testid="stMetricValue"] {font-weight: 650;}
[data-testid="stImage"] img {border-radius: 10px;}
[data-testid="stCameraInput"] video {max-height: 360px; object-fit: contain;}
[data-testid="stCameraInput"] img {max-height: 360px; object-fit: contain;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(max_entries=2)
def load_detector(weights, revision, device, low_threshold):
    detector = WasteDetector(weights, device=device, confidence=low_threshold)
    names = detector.model.names
    labels = names.values() if isinstance(names, dict) else names
    if {normalize(str(label)) for label in labels} != TRAINED_CLASSES or len(labels) != 6:
        raise ValueError("This checkpoint does not match the six-class waste dataset.")
    return detector

def decode_upload(raw):
    if len(raw) > 20 * 1024 * 1024:
        raise ValueError("Please choose an image smaller than 20 MB.")
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("The file is not a readable image.")
    if frame.shape[0] * frame.shape[1] > 25_000_000:
        raise ValueError("Please resize the image to fewer than 25 megapixels.")
    return frame

def show_results(output, rows, ms, model_name):
    counts = category_counts(rows)
    cols = st.columns(4)
    cols[0].metric("Detections", len(rows))
    cols[1].metric("Recyclable", counts["Recyclable"])
    cols[2].metric("Organic", counts["Organic"])
    cols[3].metric("Needs review", counts["Uncertain"])
    st.caption(f"{model_name} · Frame processing: {ms:.1f} ms (inference, sorting and annotation; not browser latency)")
    if not rows:
        st.info("No objects were detected above the detection threshold. This does not establish that the image contains no waste.")
        return
    if counts["Uncertain"]:
        st.warning("Review uncertain detections manually. Low confidence is not a disposal recommendation.")
    if counts["Hazardous"] or counts["Residual"]:
        st.caption(f"Other suggestions: Hazardous {counts['Hazardous']} · Residual {counts['Residual']}")
    st.subheader("Detection details")
    table = [
        {"Object": i, "Material": r["label"].title(), "Confidence": f"{r['confidence']:.1%}",
         "Suggested category": r["category"], "Decision reason": r["reason"],
         "Bounding box (pixels)": ", ".join(map(str, r["bbox"]))}
        for i, r in enumerate(rows, 1)
    ]
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption("Confidence is a model score, not a verified probability or a guarantee of correct sorting.")
    c1, c2 = st.columns(2)
    ok, encoded = cv2.imencode(".png", output)
    if ok:
        c1.download_button("Download annotated image", encoded.tobytes(), "waste_detection.png", "image/png", use_container_width=True)
    c2.download_button("Download detection results (CSV)", export_csv(rows), "waste_detection.csv", "text/csv", use_container_width=True)

with st.sidebar:
    st.title("♻️ Smart Recycling")
    page = st.radio("Workspace", ["Analyze waste", "Session dashboard", "Sorting guide"], label_visibility="collapsed")
    st.divider()
    if page == "Analyze waste":
        st.subheader("Detection settings")
        models = available_models(ROOT)
        selected = st.selectbox("Trained model", list(models), disabled=not models,
                                placeholder="No trained model available")
        device_label = st.selectbox("Processing device", ["CPU", "NVIDIA GPU (CUDA 0)"],
                                    help="Use CPU while another model is training on the GPU.")
        device = "cpu" if device_label == "CPU" else "0"
        threshold = st.slider("Decision confidence", .10, .95, .50, .05,
                              help="Detections below this threshold are marked Uncertain.")
        low_threshold = min(.25, threshold)
        st.caption(f"Detection threshold: {low_threshold:.2f}")
        st.divider()
    st.caption("Local processing · No automatic image storage")
    st.caption("Bachelor project · v0.3")

if page == "Session dashboard":
    st.title("Session dashboard")
    st.caption("Recorded image and snapshot analyses from this browser session. Live video frames are excluded.")
    records = st.session_state.get("scan_history", [])
    stats = summarize(records)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scans", stats["scans"])
    c2.metric("Detections", stats["detections"])
    c3.metric("Needs review", stats["categories"]["Uncertain"])
    c4.metric("Median processing", "—" if stats["median_ms"] is None else f"{stats['median_ms']:.0f} ms")
    if not records:
        st.info("No scans recorded yet. Select Analyze waste to start.")
    else:
        import pandas as pd
        left, right = st.columns(2)
        with left:
            st.subheader("Sorting categories")
            st.bar_chart(pd.DataFrame({"Category": list(stats["categories"]), "Detections": list(stats["categories"].values())}),
                         x="Category", y="Detections", color="#087F5B")
        with right:
            st.subheader("Predicted materials")
            if stats["materials"]:
                st.bar_chart(pd.DataFrame({"Material": list(stats["materials"]), "Detections": list(stats["materials"].values())}),
                             x="Material", y="Detections", color="#426D9D")
            else:
                st.info("No objects detected in the recorded scans.")
        st.subheader("Scan history")
        history = [{"Time (UTC)": r["time"], "Model": r["model"], "Source": r["source"],
                    "Device": r["device"], "Detections": r["detections"], "Needs review": r["categories"]["Uncertain"],
                    "Processing (ms)": r["processing_ms"], "Decision threshold": r["decision_threshold"]}
                   for r in reversed(records)]
        st.dataframe(history, hide_index=True, use_container_width=True)
        st.caption(f"Up to {HISTORY_LIMIT} scan summaries are retained in session memory. Repeated scans count separately; detections are not unique items or verified recycling outcomes.")
        a, b = st.columns(2)
        a.download_button("Export session history (CSV)", export_history(records), "scan_history.csv", "text/csv", use_container_width=True)
        if b.button("Clear session history", use_container_width=True):
            st.session_state["scan_history"] = []
            st.rerun()
    st.stop()

if page == "Sorting guide":
    st.title("Sorting guide")
    st.caption("The six trained material classes and their provisional sorting categories.")
    cols = st.columns(2)
    with cols[0]:
        with st.container(border=True):
            st.subheader("Recyclable")
            st.write("Cardboard · Glass · Metal · Paper · Plastic")
            st.caption("Check local acceptance rules, contamination and mixed materials.")
    with cols[1]:
        with st.container(border=True):
            st.subheader("Organic")
            st.write("Biodegradable")
            st.caption("Confirm whether the material is accepted in the local organic waste stream.")
    with st.container(border=True):
        st.subheader("Needs review")
        st.write("Predictions below the decision confidence threshold or without a definitive sorting rule require manual verification.")
        st.caption("The model can misidentify unfamiliar objects; a high score does not establish safety.")
    st.warning("Hazardous and residual waste have no dedicated trained classes. Do not use this prototype as an authoritative disposal or safety system.")
    st.stop()

st.title("Waste detection")
st.caption("Analyze a photo or camera feed and review suggested sorting categories.")
if not models:
    st.warning("No trained checkpoint found. Place a trusted six-class best.pt in models/ or finish the baseline training run.")
    st.stop()

weights = models[selected]
if selected.startswith("YOLOv8s"):
    st.warning("Use the comparator only after its training has finished.")
if device == "0":
    import torch
    if not torch.cuda.is_available():
        st.error("CUDA is not available. Select CPU or check the CUDA environment.")
        st.stop()
try:
    revision = weights.stat().st_mtime_ns
    rules_revision = RULES.stat().st_mtime_ns
    classifier = WasteClassifier.from_file(RULES, threshold)
except (OSError, ValueError) as exc:
    st.error(f"Could not access the checkpoint or sorting rules: {exc}")
    st.stop()

mode = st.radio("Input source", ["Image upload", "Camera snapshot", "Live camera"], horizontal=True)
st.caption("Provisional sorting guidance. No dedicated hazardous or residual class; verify ambiguous items and local rules.")
if mode == "Live camera":
    st.subheader("Live detection")
    st.caption("Stop the stream before changing settings. Grant browser camera permission when prompted. No audio is recorded.")
    try:
        import av
        from streamlit_webrtc import webrtc_streamer, WebRtcMode
        detector = load_detector(str(weights), revision, device, low_threshold)
        def callback(frame):
            image = frame.to_ndarray(format="bgr24")
            try:
                output, rows, ms = process_frame(image, detector, classifier)
                counts = category_counts(rows)
                summary = f"Objects: {len(rows)} | Recyclable: {counts['Recyclable']} | Organic: {counts['Organic']} | Review: {counts['Uncertain']} | {ms:.0f} ms"
                cv2.rectangle(output, (0, 0), (output.shape[1], 29), (28, 42, 35), -1)
                cv2.putText(output, summary, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
                return av.VideoFrame.from_ndarray(output, format="bgr24")
            except Exception:
                cv2.putText(image, "Inference error - stop stream and check device", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
                return av.VideoFrame.from_ndarray(image, format="bgr24")
        key = hashlib.sha256(f"{weights}:{revision}:{rules_revision}:{device}:{threshold}".encode()).hexdigest()[:16]
        webrtc_streamer(key=f"waste-camera-{key}", mode=WebRtcMode.SENDRECV,
                        video_frame_callback=callback, media_stream_constraints={"video": True, "audio": False},
                        async_processing=True)
    except Exception as exc:
        st.error(f"Live camera could not start: {exc}")
        st.info("Try Camera snapshot instead. It does not require WebRTC.")
else:
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Input")
            upload = (st.file_uploader("Choose a JPEG or PNG image", type=["jpg", "jpeg", "png"])
                      if mode == "Image upload" else st.camera_input("Take a photo"))
            run = st.button("Analyze waste", type="primary", disabled=upload is None, use_container_width=True)
            if upload is None:
                st.caption("Select a clear image with visible waste.")
    saved = None
    if upload is None:
        st.session_state.pop("analysis_result", None)
    else:
        try:
            raw = upload.getvalue()
            frame = decode_upload(raw)
            fingerprint = (mode, hashlib.sha256(raw).hexdigest(), str(weights), revision, rules_revision, device, threshold)
            saved = st.session_state.get("analysis_result")
            if saved and saved["fingerprint"] != fingerprint:
                st.session_state.pop("analysis_result", None)
                saved = None
            if mode == "Image upload":
                left.image(frame, channels="BGR", caption="Original image", use_container_width=True)
            if run:
                st.session_state.pop("analysis_result", None)
                saved = None
                with st.spinner("Detecting waste materials..."):
                    detector = load_detector(str(weights), revision, device, low_threshold)
                    output, rows, ms = process_frame(frame, detector, classifier)
                saved = {"fingerprint": fingerprint, "output": output, "rows": rows, "ms": ms}
                st.session_state["analysis_result"] = saved
                record = scan_record(rows, model=selected, device=device_label, source=mode,
                                     decision_threshold=threshold, detection_threshold=low_threshold, ms=ms)
                st.session_state["scan_history"] = append_scan(st.session_state.get("scan_history", []), record)
        except Exception as exc:
            saved = None
            st.error(f"Could not process the image: {exc}")
    with right:
        with st.container(border=True):
            st.subheader("Detection preview")
            if saved:
                st.image(saved["output"], channels="BGR", caption="Annotated detection", use_container_width=True)
            else:
                st.info("Your annotated image will appear here after you select Analyze waste.")
    if saved:
        st.divider()
        show_results(saved["output"], saved["rows"], saved["ms"], selected)
