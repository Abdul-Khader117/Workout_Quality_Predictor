"""
FastAPI server for the workout quality prediction system.
Optimized for high-performance real-time processing and low-latency streaming.
"""

import cv2
import json
import time
import uuid
import asyncio
import datetime
import threading
import tempfile
import numpy as np
import torch
import pickle
from pathlib import Path
from collections import deque, Counter
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request, UploadFile, File, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import gc

import sys
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.pose_estimation.mediapipe_pose import PoseEstimator
from src.feature_extraction.mixed_features import MixedFeatureExtractor
from src.models.exercise_classifier import create_model
from src.quality.adaptive_rep_counter import AdaptiveRepCounter, ADAPTIVE_EXERCISE_MAP
from src.quality.form_scorer import FormScorer
from src.quality.push_up_guard import compute_trunk_angle
from src.logger import logging

# Optimize PyTorch for low-resource environments
torch.set_num_threads(1)
if hasattr(torch, 'set_grad_enabled'):
    torch.set_grad_enabled(False)

logger = logging.getLogger(__name__)

# ── Video-job store (in-memory, sufficient for single-user local app) ────────
# Maps job_id (str) → status dict
_video_jobs: dict = {}

class WorkoutSession:
    """Manages a single workout session with a dedicated processing thread."""

    def __init__(
        self,
        model_path: str = "artifacts/models/bilstm/best_model.pt",
        scaler_path: str = "data/processed/bilstm/scaler.pkl",
        confidence_threshold: float = 0.5,
        window_size: int = 30,
        device: str = None,
        camera_id: int = 0,
    ):
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.confidence_threshold = confidence_threshold
        self.window_size = window_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.camera_id = camera_id
        
        self.is_active = False
        self._cap = None
        self._worker_thread = None
        self._stop_event = threading.Event()

        # Shared data between worker and API
        self.latest_payload = {"status": "inactive"}
        self.latest_frame_bytes = None
        self.workout_history = []
        
        self.session_start_time = None
        
        # Buffers
        self.pose_buffer = deque(maxlen=self.window_size)
        self.prediction_buffer = deque(maxlen=15)
        self.fps_buffer = deque(maxlen=30)
        
        # Tracking state
        self.current_prediction = "Buffering..."
        self.current_confidence = 0.0
        self._last_form_feedback = None
        self._last_rep_count = 0
        self._current_tracked_exercise = None

        # Lazy initialization state
        self._model_loaded = False
        self._pose_loaded = False
        self.rep_counter = None
        self.form_scorer = None

    def _ensure_resources_loaded(self):
        """Lazy load model and pose estimator to save memory when idle."""
        if not self._pose_loaded:
            logger.info("Initializing Pose Estimator (Complexity 0 for low RAM)...")
            self.pose_estimator = PoseEstimator(model_complexity=0)
            self.rep_counter = AdaptiveRepCounter()
            self.form_scorer = FormScorer(smoothing_window=15)
            self._pose_loaded = True

        if not self._model_loaded:
            logger.info(f"Loading Model to {self.device}...")
            # Load only strictly necessary data from checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
            self.num_classes = checkpoint.get("num_classes", 4)
            self.class_mapping = checkpoint.get("class_mapping", {})
            self.id_to_class = {v: k for k, v in self.class_mapping.items()}
            
            model_config = checkpoint.get("model_config", {"hidden_size": 73, "dropout": 0.2})
            self.model = create_model("bilstm", self.num_classes, model_config)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device).eval()
            
            # Scaler
            with open(self.scaler_path, "rb") as f:
                scaler = pickle.load(f)
            self.feature_extractor = MixedFeatureExtractor(use_scaler=True)
            self.feature_extractor.scaler = scaler
            
            self._model_loaded = True
            gc.collect() # Immediate cleanup after heavy load
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _worker_loop(self):
        """Dedicated thread to process camera at a stable FPS."""
        logger.info("Background worker started")
        
        while not self._stop_event.is_set():
            if not self.is_active or self._cap is None:
                time.sleep(0.1)
                continue

            try:
                loop_start = time.time()
                ret, frame = self._cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # 1. Pose Detection
                landmarks = self.pose_estimator.process_frame(frame)
                
                # 2. AI Inference
                if landmarks is not None:
                    self.pose_buffer.append(landmarks)
                    if len(self.pose_buffer) == self.window_size:
                        pred, conf = self._predict_from_window()
                        self.prediction_buffer.append(pred)
                        self.current_prediction = self._smooth_predictions()
                        self.current_confidence = conf

                    # 3. Quality Analysis
                    self._update_quality(landmarks, self.current_prediction)
                    annotated = self._draw_annotated(frame, landmarks)
                else:
                    annotated = frame.copy()
                    cv2.putText(annotated, "Detecting Pose...", (20, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)

                # 4. Global State Update
                self._update_state(annotated)

                # Cap FPS at 30 to prevent CPU melting
                elapsed = time.time() - loop_start
                sleep_time = max(0, (1.0/30.0) - elapsed)
                time.sleep(sleep_time)
                
                # Record actual FPS
                total_time = time.time() - loop_start
                self.fps_buffer.append(1.0/total_time if total_time > 0 else 0)
            except Exception as e:
                logger.error(f"Error in worker loop: {e}")
                time.sleep(0.1)

        logger.info("Background worker stopped")

    def _update_state(self, frame):
        """Prepares the final payload for the frontend."""
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        self.latest_frame_bytes = jpeg.tobytes()

        reps = self.rep_counter.count if self.rep_counter else 0
        prog = self.rep_counter.get_rep_progress() if self.rep_counter else 0
        hint = self.rep_counter.get_feedback() if hasattr(self.rep_counter, "get_feedback") else ""
        
        score = self._last_form_feedback.score if self._last_form_feedback else 0.0
        issues = self._last_form_feedback.issues if self._last_form_feedback else []
        danger = self._last_form_feedback.danger_landmarks if self._last_form_feedback else []

        state = "buffering"
        if self.current_prediction not in ("Buffering...", "Unsure"):
            if self.current_confidence > 0.7: state = "confident"
            elif self.current_confidence > 0.5: state = "medium"
            else: state = "low"
        elif self.current_prediction == "Unsure":
            state = "unsure"

        self.latest_payload = {
            "status": "active",
            "fps": round(float(np.mean(self.fps_buffer)), 1) if self.fps_buffer else 0,
            "buffer_fill": len(self.pose_buffer),
            "buffer_max": self.window_size,
            "prediction": {
                "class": self.current_prediction,
                "confidence": round(self.current_confidence, 2),
                "state": state
            },
            "quality": {
                "reps": reps,
                "rep_progress": round(prog, 2),
                "form_score": round(score, 1),
                "rep_hint": hint or "",
                "form_issues": issues,
                "danger_landmarks": danger
            }
        }

    def start(self):
        if self.is_active: return
        self._ensure_resources_loaded()

        # Reset One Euro Filter so stale state from a previous session doesn't
        # pollute the new session's landmark stream.
        if hasattr(self, 'pose_estimator'):
            self.pose_estimator.reset_filter()

        self._cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self.is_active = True
        self.session_start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.workout_history = []
        self._last_rep_count = 0
        self.pose_buffer.clear()
        self.rep_counter.reset()
        self.form_scorer.reset()

        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()
        logger.info("Session active")

    def stop(self):
        self.is_active = False
        self._stop_event.set()
        if self._worker_thread:
            # More aggressive thread termination
            self._worker_thread.join(timeout=1.0)
            self._worker_thread = None

        if self._cap:
            self._cap.release()
            self._cap = None
        
        # Reset payload to inactive status
        self.latest_payload = {"status": "inactive"}
        self.latest_frame_bytes = None
        
        # Explicitly release MediaPipe resources to free RAM
        if self._pose_loaded and hasattr(self, "pose_estimator"):
            del self.pose_estimator
            self._pose_loaded = False
            
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        logger.info("Session stopped and resources released")

    def _predict_from_window(self):
        pose_sequence = np.array(list(self.pose_buffer))
        features = self.feature_extractor.extract_and_normalize(pose_sequence)
        features_tensor = torch.from_numpy(features).float().unsqueeze(0).to(self.device).detach()
        
        with torch.inference_mode():
            outputs = self.model(features_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred_id = torch.max(probs, dim=1)
        
        c = conf.item()
        p = pred_id.item()
        if c < self.confidence_threshold: return "Unsure", c
        return self.id_to_class.get(p, f"Class_{p}"), c

    def _smooth_predictions(self):
        if not self.prediction_buffer: return "Buffering..."
        valid = [p for p in self.prediction_buffer if p not in ("Buffering...", "Unsure")]
        if not valid: return "Unsure" if "Unsure" in self.prediction_buffer else "Buffering..."
        return Counter(valid).most_common(1)[0][0]

    def _update_quality(self, landmarks, exercise_name):
        if exercise_name in ("Buffering...", "Unsure"): 
            self._last_form_feedback = None
            return
        self.rep_counter.update(landmarks, exercise_name)
        self._last_form_feedback = self.form_scorer.score(landmarks, exercise_name)

        if self.rep_counter.count > self._last_rep_count:
            self.workout_history.append({
                "timestamp": datetime.datetime.now().strftime("%H:%M:%S"),
                "exercise": exercise_name,
                "rep_number": self.rep_counter.count,
                "form_score": self._last_form_feedback.score if self._last_form_feedback else 0
            })
            self._last_rep_count = self.rep_counter.count

    def _draw_annotated(self, frame, landmarks):
        # Premium HUD drawing
        annotated = frame.copy()
        annotated = self.pose_estimator.draw_landmarks(annotated, landmarks)
        
        # Draw dynamic bounding box based on confidence
        bbox = self.pose_estimator.estimate_bounding_box(landmarks)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v * (w if i%2==0 else h)) for i, v in enumerate(bbox)]
        
        color = (232, 111, 124) # Lavender/Purple (matches frontend)
        if self.current_confidence > 0.8: color = (133, 184, 29) # Teal
        
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{self.current_prediction.upper()} ({int(self.current_confidence*100)}%)", 
                    (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return annotated

    def get_summary_data(self) -> dict:
        """Generate a full summary for the frontend cards and charts."""
        if not self.workout_history:
            return {
                "session_start": self.session_start_time or "",
                "exercises": 0, "total_reps": 0, "avg_quality": 0, "accuracy": 0,
                "form_over_time": [], "exercise_summaries": [], "rep_timeline": []
            }

        summary_stats = {}
        for entry in self.workout_history:
            ex = entry["exercise"]
            score = entry["form_score"]
            if ex not in summary_stats:
                summary_stats[ex] = {"reps": 0, "scores": []}
            summary_stats[ex]["reps"] += 1
            summary_stats[ex]["scores"].append(score)

        overall_reps = len(self.workout_history)
        overall_scores = [d["form_score"] for d in self.workout_history]
        avg_quality = sum(overall_scores) / overall_reps if overall_reps > 0 else 0
        # Accuracy is the % of reps that are 'Great Form' (>= 60%)
        great_reps = sum(1 for s in overall_scores if s >= 60)
        accuracy = (great_reps / overall_reps * 100) if overall_reps > 0 else 0

        # Building schema the frontend expects
        exercise_summaries = []
        for ex, data in summary_stats.items():
            ex_avg = sum(data["scores"]) / data["reps"]
            ex_great = sum(1 for s in data["scores"] if s >= 60)
            exercise_summaries.append({
                "name": ex,
                "reps": data["reps"],
                "avg_score": round(ex_avg, 1),
                "great_form_pct": round(ex_great / data["reps"] * 100, 1),
                "great_reps": ex_great,
                "scores": [round(s, 1) for s in data["scores"]]
            })

        return {
            "session_start": self.session_start_time,
            "exercises": len(summary_stats),
            "total_reps": overall_reps,
            "avg_quality": round(avg_quality, 1),
            "accuracy": round(accuracy, 1),
            "form_over_time": [{"rep": i+1, "exercise": d.get("exercise", "Unknown"), "score": d.get("form_score", 0)} for i, d in enumerate(self.workout_history)],
            "exercise_summaries": exercise_summaries,
            "rep_timeline": [{"timestamp": d.get("timestamp", ""), "exercise": d.get("exercise", "Unknown"), "rep_number": d.get("rep_number", 0), "score": d.get("form_score", 0)} for d in self.workout_history]
        }

# ══════════════════════════════════════════════════════════════════════════════
# API
# ══════════════════════════════════════════════════════════════════════════════

session = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global session
    session = WorkoutSession()
    yield
    if session: session.stop()

app = FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/session/start")
async def start():
    session.start()
    return {"status": "started"}

@app.post("/session/end")
async def end():
    session.stop()
    return {"status": "ended"}

@app.get("/stream")
async def sse_stream(request: Request):
    async def event_generator():
        while True:
            if await request.is_disconnected(): break
            yield f"data: {json.dumps(session.latest_payload)}\n\n"
            await asyncio.sleep(0.05) # 20Hz update is enough for UI
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/video_feed")
async def video_feed():
    def generate():
        while True:
            if session.latest_frame_bytes:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + session.latest_frame_bytes + b'\r\n')
            time.sleep(0.033)
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")



# ══════════════════════════════════════════════════════════════════════════════
# Phase 3 — Async Video Import Pipeline
# ══════════════════════════════════════════════════════════════════════════════

# Temporary upload directory (created next to api_server.py)
_UPLOAD_DIR = project_root / "tmp_uploads"
_UPLOAD_DIR.mkdir(exist_ok=True)

# Mount it so frontend can load output videos/logs
app.mount("/downloads", StaticFiles(directory=str(_UPLOAD_DIR)), name="downloads")


def _process_video_job(job_id: str, video_path: str, output_dir: str) -> None:
    """
    Background worker: runs full inference on an uploaded video.

    Steps
    -----
    1. Open the video with OpenCV and extract pose landmarks frame-by-frame.
    2. Classify each 30-frame window using the session's BiLSTM model.
    3. Run RepCounter + FormScorer exactly as in the live stream.
    4. Overlay skeleton, label, rep count, and form score onto each frame using
       OpenCV VideoWriter (no FFmpeg dependency).
    5. Write a "PerfectLog" JSON: timestamps, rep counts, trunk angles,
       per-rep form scores.
    6. Update the _video_jobs store so /job-status can be polled.
    """
    global _video_jobs

    _video_jobs[job_id] = {"status": "processing", "progress": 0, "error": None}

    try:
        # --- Resolve model files using session paths ---
        session._ensure_resources_loaded()

        # Dedicated pose estimator for video (static_image_mode off for speed)
        vid_pose = PoseEstimator(
            model_complexity=0,
            smooth_landmarks=True,
            use_one_euro_filter=True,
        )
        vid_rep_counter = AdaptiveRepCounter()
        vid_form_scorer = FormScorer(smoothing_window=10)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps       = max(int(cap.get(cv2.CAP_PROP_FPS)), 1)
        width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frm = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_video_path = str(Path(output_dir) / f"{job_id}_annotated.mp4")
        # Use avc1 (H.264) for web compatibility. If it fails, fallback to mp4v.
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            logger.warning("avc1 codec failed, falling back to mp4v")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

        # Sliding window buffer (same window_size as live session)
        window_size = session.window_size
        pose_buf: deque = deque(maxlen=window_size)
        pred_buf: deque = deque(maxlen=15)

        # PerfectLog accumulators
        perfect_log: list = []
        danger_log: list = [] # List of [timestamp_s, [[x, y], ...]]
        overall_rep_total = 0 # Total reps across all exercises in the video
        counter_last_val = 0  # To track increments even after counter resets on switch
        frame_idx = 0
        current_pred = "Buffering..."
        current_conf = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            landmarks = vid_pose.process_frame(frame)

            if landmarks is not None:
                pose_buf.append(landmarks)

                # --- Classify ---
                if len(pose_buf) == window_size:
                    pose_seq = np.array(list(pose_buf))
                    feats = session.feature_extractor.extract_and_normalize(pose_seq)
                    feats_t = torch.from_numpy(feats).float().unsqueeze(0).to(session.device)
                    with torch.inference_mode():
                        out_t = session.model(feats_t)
                        probs = torch.softmax(out_t, dim=1)
                        conf_t, pid_t = torch.max(probs, dim=1)
                    c = conf_t.item()
                    p = pid_t.item()
                    raw_pred = session.id_to_class.get(p, f"Class_{p}") if c >= session.confidence_threshold else "Unsure"
                    pred_buf.append(raw_pred)
                    valid = [x for x in pred_buf if x not in ("Unsure",)]
                    current_pred = Counter(valid).most_common(1)[0][0] if valid else "Unsure"
                    current_conf = c

                # --- Rep counting & form scoring ---
                if current_pred not in ("Buffering...", "Unsure"):
                    vid_rep_counter.update(landmarks, current_pred)
                    fb = vid_form_scorer.score(landmarks, current_pred)

                    # Record danger landmarks for THIS frame
                    if fb.danger_landmarks:
                        danger_log.append({
                            "t": round(frame_idx / fps, 3),
                            "pts": fb.danger_landmarks
                        })

                    new_count = vid_rep_counter.count
                    if new_count > counter_last_val:
                        overall_rep_total += 1
                        counter_last_val = new_count
                        
                        trunk_ang = compute_trunk_angle(landmarks)
                        ts_sec = frame_idx / fps
                        perfect_log.append({
                            "rep_number":  overall_rep_total,
                            "exercise_rep": new_count,
                            "timestamp_s": round(ts_sec, 2),
                            "timestamp":   str(datetime.timedelta(seconds=int(ts_sec))),
                            "exercise":    current_pred,
                            "form_score":  round(fb.score, 1),
                            "trunk_angle": round(trunk_ang, 1),
                            "issues":      fb.issues,
                            "danger_landmarks": fb.danger_landmarks,
                        })
                    elif new_count < counter_last_val:
                        counter_last_val = new_count

                # --- Annotate frame ---
                annotated = vid_pose.draw_landmarks(frame, landmarks)

                # HUD overlay
                overlay = annotated.copy()
                cv2.rectangle(overlay, (8, 8), (400, 100), (20, 20, 20), -1)
                cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)

                font      = cv2.FONT_HERSHEY_SIMPLEX
                conf_clr  = (0, 200, 80) if current_conf > 0.7 else (0, 200, 255)
                cv2.putText(annotated, f"{current_pred.upper()} ({int(current_conf*100)}%)",
                            (14, 35), font, 0.7, conf_clr, 2)
                cv2.putText(annotated, f"Reps: {vid_rep_counter.count}",
                            (14, 60), font, 0.65, (0, 255, 0), 2)
                cv2.putText(annotated, f"Form: {fb.score:.0f}/100" if current_pred not in ("Buffering...", "Unsure") else "Analyzing...",
                            (14, 85), font, 0.6, (200, 200, 200), 1)

                # Feedback text
                hint = vid_rep_counter.get_feedback()
                if hint:
                    cv2.putText(annotated, hint, (14, height - 20), font, 0.6, (0, 255, 255), 1)

            else:
                annotated = frame.copy()
                cv2.putText(annotated, "No pose detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 100, 255), 2)

            writer.write(annotated)
            frame_idx += 1

            # Update progress every 30 frames
            if frame_idx % 30 == 0 and total_frm > 0:
                _video_jobs[job_id]["progress"] = round(frame_idx / total_frm * 100)

        cap.release()
        writer.release()
        vid_pose.__del__()

        # --- Write PerfectLog JSON ---
        json_log_path = str(Path(output_dir) / f"{job_id}_perfect_log.json")
        perfect_log_doc = {
            "job_id":          job_id,
            "source_video":    video_path,
            "total_reps":      overall_rep_total,
            "annotated_video": out_video_path,
            "reps":            perfect_log,
            "danger_log":      danger_log,
        }
        with open(json_log_path, "w") as f:
            json.dump(perfect_log_doc, f, indent=2)

        # --- Write Human-Readable TXT Log ---
        txt_log_path = str(Path(output_dir) / f"{job_id}_workout_report.txt")
        with open(txt_log_path, "w") as f:
            f.write("="*40 + "\n")
            f.write("       REPAI WORKOUT ANALYSIS REPORT\n")
            f.write("="*40 + "\n\n")
            f.write(f"Job ID:      {job_id}\n")
            f.write(f"Timestamp:   {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Reps:  {overall_rep_total}\n")
            
            great_reps = sum(1 for r in perfect_log if r["form_score"] >= 60)
            accuracy = (great_reps / overall_rep_total * 100) if overall_rep_total > 0 else 0
            f.write(f"Form Acc:    {accuracy:.1f}% (reps >= 60%)\n\n")
            
            f.write("-" * 60 + "\n")
            f.write(f"{'REP #':<6} | {'EXERCISE':<15} | {'SCORE':<5} | {'ISSUES'}\n")
            f.write("-" * 60 + "\n")
            
            for r in perfect_log:
                issues_str = ", ".join(r["issues"]) if r["issues"] else "None"
                f.write(f"{r['rep_number']:<6} | {r['exercise']:<15} | {int(r['form_score']):<5} | {issues_str}\n")
            
            f.write("-" * 60 + "\n\n")
            f.write("End of Report\n")

        _video_jobs[job_id] = {
            "status":          "done",
            "progress":        100,
            "error":           None,
            "total_reps":      overall_rep_total,
            "annotated_video": out_video_path,
            "perfect_log":     json_log_path,
            "report_txt":      txt_log_path,
            "reps":            perfect_log,
            "danger_log":      danger_log,
        }
        logger.info(f"Video job {job_id} complete — {overall_rep_total} total reps detected")

    except Exception as exc:
        logger.error(f"Video job {job_id} failed: {exc}", exc_info=True)
        _video_jobs[job_id] = {
            "status": "error",
            "progress": 0,
            "error": str(exc),
        }


@app.post("/upload-video")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Accept an MP4 upload, save it to a temp folder, and enqueue background
    processing. Returns a job_id immediately so the client can poll
    /job-status/{job_id}.
    """
    if not file.filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
        return JSONResponse({"error": "Unsupported file type. Upload an MP4, MOV, AVI, or MKV."}, status_code=400)

    job_id = str(uuid.uuid4())
    save_path = _UPLOAD_DIR / f"{job_id}_{file.filename}"

    # Stream upload to disk
    with open(save_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):  # 1 MB chunks
            f.write(chunk)

    _video_jobs[job_id] = {"status": "queued", "progress": 0, "error": None}

    # Hand off to background thread — uses FastAPI's thread-pool executor
    background_tasks.add_task(
        _process_video_job,
        job_id=job_id,
        video_path=str(save_path),
        output_dir=str(_UPLOAD_DIR),
    )

    logger.info(f"Video job {job_id} queued ({file.filename})")
    return {"job_id": job_id, "status": "queued"}


@app.get("/job-status/{job_id}")
async def job_status(job_id: str):
    """
    Poll the status of an async video processing job.

    Returns status, progress (0-100), and — when done — the full PerfectLog
    payload including per-rep timestamps, form scores, and trunk angles.
    """
    job = _video_jobs.get(job_id)
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return job


@app.get("/session_summary")
async def get_summary():
    return session.get_summary_data()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

