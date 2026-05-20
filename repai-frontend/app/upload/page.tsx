"use client";

import { useState, useRef, useEffect } from "react";
import { useRouter } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud, CheckCircle, Video, FileVideo, ChevronLeft, AlertCircle, Download, FileText, Share2 } from "lucide-react";
import Topbar from "@/components/shared/Topbar";
import HeroStats from "@/components/summary/HeroStats";
import FormChart from "@/components/summary/FormChart";
import ExerciseCard from "@/components/summary/ExerciseCard";
import type { SessionSummary, ExerciseSummary } from "@/lib/types";

interface RepLog {
  rep_number: number;
  timestamp_s: number;
  timestamp: string;
  exercise: string;
  form_score: number;
  trunk_angle: number;
  issues: string[];
}

interface DangerEntry {
  t: number;
  pts: [number, number][];
}

interface JobResult {
  status: string;
  progress: number;
  error: string | null;
  total_reps?: number;
  annotated_video?: string;
  perfect_log?: string;
  report_txt?: string;
  reps?: RepLog[];
  danger_log?: DangerEntry[];
}

export default function UploadPage() {
  const router = useRouter();
  
  const [file, setFile] = useState<File | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobResult, setJobResult] = useState<JobResult | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [videoTime, setVideoTime] = useState(0);
  
  const fileInputRef = useRef<HTMLInputElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Synchronized Drawing Effect for Video Playback
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !jobResult?.danger_log) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Set canvas dimensions to match display size
    const rect = canvas.getBoundingClientRect();
    if (canvas.width !== rect.width || canvas.height !== rect.height) {
      canvas.width = rect.width;
      canvas.height = rect.height;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Find entries near the current video time (0.2s window)
    const activeEntries = jobResult.danger_log.filter(
      entry => Math.abs(entry.t - videoTime) < 0.15
    );

    activeEntries.forEach(entry => {
      entry.pts.forEach(([px, py]) => {
        const x = px * canvas.width;
        const y = py * canvas.height;

        // Glowing red danger patch
        const gradient = ctx.createRadialGradient(x, y, 5, x, y, 30);
        gradient.addColorStop(0, "rgba(255, 50, 50, 0.7)");
        gradient.addColorStop(1, "rgba(255, 50, 50, 0)");
        
        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.arc(x, y, 30, 0, 2 * Math.PI);
        ctx.fill();

        ctx.strokeStyle = "rgba(255, 255, 255, 0.4)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 10, 0, 2 * Math.PI);
        ctx.stroke();
      });
    });
  }, [videoTime, jobResult]);

  // Poll for job status once we have a jobId and aren't done
  useEffect(() => {
    if (!jobId) return;
    
    // Stop polling if we reached a terminal state
    if (jobResult?.status === "done" || jobResult?.status === "error") {
      return;
    }

    const intervalId = setInterval(async () => {
      try {
        const res = await fetch(`http://localhost:8000/job-status/${jobId}`);
        if (!res.ok) return;
        const data: JobResult = await res.json();
        
        setJobResult(data);
        if (data.status === "error") {
          setErrorMsg(data.error || "Unknown error occurred during processing.");
        }
      } catch (err) {
        console.error("Polling error", err);
      }
    }, 1000);

    return () => clearInterval(intervalId);
  }, [jobId, jobResult?.status]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      setFile(e.target.files[0]);
      setErrorMsg("");
      setJobId(null);
      setJobResult(null);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      setErrorMsg("Please select a video file first.");
      return;
    }
    
    setErrorMsg("");
    setIsUploading(true);
    
    const formData = new FormData();
    formData.append("file", file);
    
    try {
      const res = await fetch("http://localhost:8000/upload-video", {
        method: "POST",
        body: formData,
      });
      
      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.error || "Upload failed");
      }
      
      const data = await res.json();
      setJobId(data.job_id);
    } catch (err: any) {
      setErrorMsg(err.message || "Cannot connect to the server.");
    } finally {
      setIsUploading(false);
    }
  };

  const getDownloadUrl = (path?: string) => {
    if (!path) return "";
    const filename = path.split(/[/\\]/).pop();
    return `http://localhost:8000/downloads/${filename}`;
  };

  const getSummary = (): SessionSummary | null => {
    if (!jobResult || !jobResult.reps) return null;
    const reps = jobResult.reps;
    const totalReps = reps.length;
    const avgScore = totalReps > 0 ? Math.round(reps.reduce((a, r) => a + r.form_score, 0) / totalReps) : 0;
    
    const exerciseGroups: Record<string, number[]> = {};
    reps.forEach(r => {
      if (!exerciseGroups[r.exercise]) exerciseGroups[r.exercise] = [];
      exerciseGroups[r.exercise].push(r.form_score);
    });

    const exerciseSummaries: ExerciseSummary[] = Object.entries(exerciseGroups).map(([name, scores]) => {
      const eReps = scores.length;
      const eAvg = Math.round(scores.reduce((a, s) => a + s, 0) / eReps);
      const greatReps = scores.filter(s => s >= 60).length;
      return {
        name,
        reps: eReps,
        avg_score: eAvg,
        great_reps: greatReps,
        great_form_pct: Math.max(0, Math.round((greatReps / eReps) * 100)),
        scores
      };
    });

    const overallGreatReps = reps.filter(r => r.form_score >= 60).length;

    return {
      session_start: "Imported Video",
      exercises: Object.keys(exerciseGroups).length,
      total_reps: totalReps,
      avg_quality: avgScore,
      accuracy: totalReps > 0 ? Math.round((overallGreatReps / totalReps) * 100) : 0, 
      form_over_time: reps.map((r, i) => ({ rep: i + 1, exercise: r.exercise, score: r.form_score })),
      exercise_summaries: exerciseSummaries,
      rep_timeline: reps.map(r => ({
        timestamp: r.timestamp,
        exercise: r.exercise,
        rep_number: r.rep_number,
        score: r.form_score
      }))
    };
  };

  const summaryData = getSummary();

  return (
    <div className="min-h-screen pb-12" style={{ backgroundColor: "var(--bg-primary)" }}>
      <Topbar />

      <main className="pt-20 px-6 max-w-6xl mx-auto">
        <button
          onClick={() => router.push("/")}
          className="flex items-center gap-2 mb-6 text-sm font-medium transition-colors"
          style={{ color: "var(--text-secondary)" }}
          onMouseEnter={(e) => (e.currentTarget.style.color = "var(--text-primary)")}
          onMouseLeave={(e) => (e.currentTarget.style.color = "var(--text-secondary)")}
        >
          <ChevronLeft size={16} /> Back to Home
        </button>

        <h1 className="text-3xl font-bold mb-8" style={{ color: "var(--text-primary)" }}>
          Video Import Analysis
        </h1>

        {!jobId && !jobResult ? (
          /* ========================================================= */
          /* 1. UPLOAD VIEW                                            */
          /* ========================================================= */
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="rounded-2xl p-8 max-w-2xl mx-auto text-center border-dashed border-2"
            style={{
              backgroundColor: "var(--bg-surface)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="mb-6 flex justify-center">
              <div
                className="w-20 h-20 rounded-full flex items-center justify-center mb-4"
                style={{ backgroundColor: "var(--bg-elevated)" }}
              >
                <UploadCloud size={36} color="var(--accent-purple)" />
              </div>
            </div>
            <h2 className="text-xl font-semibold mb-2" style={{ color: "var(--text-primary)" }}>
              Upload recorded workout
            </h2>
            <p className="text-sm mb-6" style={{ color: "var(--text-secondary)" }}>
              Supported formats: MP4, MOV, AVI, MKV. The AI will extract pose landmarks, count reps, and score your form.
            </p>
            
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska"
              className="hidden"
              ref={fileInputRef}
              onChange={handleFileChange}
            />
            
            <div className="flex flex-col sm:flex-row justify-center gap-4">
              <button
                onClick={() => fileInputRef.current?.click()}
                className="px-6 py-3 rounded-xl font-medium transition-colors"
                style={{
                  backgroundColor: "var(--bg-elevated)",
                  color: "var(--text-primary)",
                  border: "1px solid var(--border-subtle)",
                }}
              >
                {file ? file.name : "Select Video File"}
              </button>
              
              <button
                onClick={handleUpload}
                disabled={!file || isUploading}
                className="px-8 py-3 rounded-xl font-semibold transition-all shadow-md disabled:opacity-50 flex items-center justify-center gap-2"
                style={{
                  background: "linear-gradient(135deg, var(--accent-purple), #5B4FCF)",
                  color: "#fff",
                }}
              >
                {isUploading ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white/40 border-t-white rounded-full animate-spin" />
                    Uploading...
                  </>
                ) : (
                  "Process Video"
                )}
              </button>
            </div>

            {errorMsg && (
              <p className="mt-6 flex items-center justify-center gap-2 text-sm" style={{ color: "var(--accent-red)" }}>
                <AlertCircle size={16} />
                {errorMsg}
              </p>
            )}
          </motion.div>
        ) : jobResult?.status === "processing" || jobResult?.status === "queued" || !jobResult ? (
          /* ========================================================= */
          /* 2. PROCESSING VIEW                                        */
          /* ========================================================= */
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="rounded-2xl p-10 max-w-lg mx-auto text-center shadow-lg"
            style={{
              backgroundColor: "var(--bg-surface)",
              border: "1px solid var(--border-subtle)",
            }}
          >
            <div className="flex justify-center mb-6">
              <div 
                className="w-16 h-16 rounded-full border-4 flex items-center justify-center animate-spin"
                style={{ 
                  borderColor: "var(--bg-elevated)", 
                  borderTopColor: "var(--accent-teal)" 
                }}
              >
                <Video size={24} style={{ color: "var(--text-primary)", animation: "spin 2s linear reverse infinite" }} />
              </div>
            </div>
            <h2 className="text-xl font-bold mb-2" style={{ color: "var(--text-primary)" }}>
              Analyzing Biomechanics...
            </h2>
            <p className="text-sm mb-8" style={{ color: "var(--text-muted)" }}>
              Extracting frame-by-frame landmarks and running classification models. This may take a few moments.
            </p>
            
            <div className="w-full h-3 rounded-full overflow-hidden" style={{ backgroundColor: "var(--bg-elevated)" }}>
              <motion.div 
                className="h-full"
                style={{ background: "linear-gradient(90deg, var(--accent-teal), var(--accent-purple))" }}
                initial={{ width: "0%" }}
                animate={{ width: `${jobResult?.progress || 0}%` }}
                transition={{ duration: 0.5 }}
              />
            </div>
            <div className="mt-3 flex justify-between text-xs font-semibold" style={{ color: "var(--text-secondary)" }}>
              <span>{jobResult?.status === "queued" ? "Queued" : "Processing"}</span>
              <span>{jobResult?.progress || 0}%</span>
            </div>
          </motion.div>
        ) : jobResult?.status === "error" ? (
          /* ========================================================= */
          /* 3. ERROR VIEW                                             */
          /* ========================================================= */
          <div className="rounded-2xl p-8 max-w-lg mx-auto text-center" style={{ backgroundColor: "var(--accent-red-15)", border: "1px solid var(--accent-red)" }}>
             <AlertCircle size={40} className="mx-auto mb-4" color="var(--accent-red)" />
             <h2 className="text-xl font-bold mb-2 text-white">Processing Failed</h2>
             <p className="text-sm text-white/80 mb-6">{errorMsg}</p>
             <button
                onClick={() => { setJobId(null); setJobResult(null); setErrorMsg(""); }}
                className="px-6 py-2 bg-white/10 rounded-lg text-white font-medium hover:bg-white/20 transition-colors"
             >
                Try Again
             </button>
          </div>
        ) : (
          /* ========================================================= */
          /* 4. RESULTS VIEW                                           */
          /* ========================================================= */
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="space-y-8"
          >
            {/* --- TOP ROW: Video & Log --- */}
            <div className="flex flex-col lg:flex-row gap-6">
              {/* Left: Annotated Video Playback */}
              <div className="flex-[5] flex flex-col gap-4">
                <div 
                  className="w-full rounded-2xl overflow-hidden shadow-xl"
                  style={{ backgroundColor: "#000", border: "1px solid var(--border-subtle)", position: "relative" }}
                >
                  <video 
                    src={getDownloadUrl(jobResult.annotated_video)} 
                    controls 
                    autoPlay 
                    className="w-full h-auto aspect-video object-contain"
                    onTimeUpdate={(e) => setVideoTime(e.currentTarget.currentTime)}
                  />
                  
                  {/* Dynamic Risk Overlay Layer */}
                  <canvas 
                    ref={canvasRef}
                    className="pointer-events-none absolute inset-0 w-full h-full z-10"
                  />
                </div>
                
                {/* Export Actions */}
                <div className="grid grid-cols-2 gap-4">
                  <a 
                    href={jobResult.annotated_video ? getDownloadUrl(jobResult.annotated_video) : "#"} 
                    target="_blank"
                    rel="noopener noreferrer"
                    download={`workout_${jobId?.slice(0,8)}_annotated.mp4`}
                    className={`flex items-center justify-center gap-2 py-3 rounded-xl font-semibold transition-all ${!jobResult.annotated_video ? "opacity-30 cursor-not-allowed" : "hover:scale-[1.02] active:scale-[0.98]"}`}
                    style={{ backgroundColor: "var(--bg-elevated)", color: "var(--text-primary)", border: "1px solid var(--border-subtle)" }}
                    onClick={(e) => !jobResult.annotated_video && e.preventDefault()}
                  >
                    <Download size={18} color="var(--accent-teal)" /> Export Video
                  </a>
                  <a 
                    href={jobResult.report_txt ? getDownloadUrl(jobResult.report_txt) : "#"} 
                    target="_blank"
                    rel="noopener noreferrer"
                    download={`workout_${jobId?.slice(0,8)}_report.txt`}
                    className={`flex items-center justify-center gap-2 py-3 rounded-xl font-semibold transition-all ${!jobResult.report_txt ? "opacity-30 cursor-not-allowed" : "hover:scale-[1.02] active:scale-[0.98]"}`}
                    style={{ backgroundColor: "var(--bg-elevated)", color: "var(--text-primary)", border: "1px solid var(--border-subtle)" }}
                    onClick={(e) => !jobResult.report_txt && e.preventDefault()}
                  >
                    <FileText size={18} color="var(--accent-purple)" /> Export Log (TXT)
                  </a>
                </div>
              </div>

              {/* Right: PerfectLog (Rep Timeline) */}
              <div 
                className="flex-[4] rounded-2xl p-6 flex flex-col h-[400px] lg:h-auto overflow-hidden"
                style={{ backgroundColor: "var(--bg-surface)", border: "1px solid var(--border-subtle)" }}
              >
                <div className="flex items-center gap-2 mb-6 pb-4" style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                  <CheckCircle size={20} color="var(--accent-teal)" />
                  <h2 className="text-xl font-bold" style={{ color: "var(--text-primary)" }}>Workout Log</h2>
                </div>

                <div className="overflow-y-auto flex-1 pr-2 space-y-3 custom-scrollbar">
                  {jobResult.reps && jobResult.reps.length > 0 ? (
                    jobResult.reps.map((rep, idx) => (
                      <div 
                        key={idx}
                        className="rounded-xl p-4 transition-colors"
                        style={{ backgroundColor: "var(--bg-elevated)", border: "1px solid transparent" }}
                        onMouseEnter={(e) => e.currentTarget.style.borderColor = "var(--border-subtle)"}
                        onMouseLeave={(e) => e.currentTarget.style.borderColor = "transparent"}
                      >
                        <div className="flex justify-between items-center mb-2">
                          <div className="flex items-baseline gap-2">
                            <span className="text-lg font-bold" style={{ color: "var(--text-primary)" }}>Rep {rep.rep_number}</span>
                            <span className="text-xs uppercase font-semibold" style={{ color: "var(--text-muted)" }}>{rep.exercise}</span>
                          </div>
                          <span className="text-sm font-mono bg-black/20 px-2 py-0.5 rounded" style={{ color: "var(--text-secondary)" }}>
                            {rep.timestamp}
                          </span>
                        </div>
                        
                        <div className="flex justify-between items-end mt-3">
                          <div className="flex flex-col gap-1">
                            {rep.issues.length > 0 ? (
                              rep.issues.map((i, k) => (
                                <span key={k} className="text-xs flex items-center gap-1.5" style={{ color: "var(--accent-orange)" }}>
                                  <AlertCircle size={12} /> {i}
                                </span>
                              ))
                            ) : (
                              <span className="text-xs flex items-center gap-1.5" style={{ color: "var(--accent-teal)" }}>
                                <CheckCircle size={12} /> Perfect form
                              </span>
                            )}
                          </div>
                          <div className="text-right">
                            <p className="text-xs mb-0.5" style={{ color: "var(--text-muted)" }}>Score</p>
                            <p className="text-xl font-bold line-height-none" style={{ color: (rep.form_score ?? 0) >= 60 ? "var(--accent-teal)" : (rep.form_score ?? 0) >= 40 ? "var(--accent-orange)" : "var(--accent-red)" }}>
                              {(rep.form_score ?? 0).toFixed(1)}
                            </p>
                          </div>
                        </div>
                      </div>
                    ))
                  ) : (
                    <div className="h-full flex flex-col items-center justify-center text-center p-6">
                      <FileVideo size={48} className="mb-4 opacity-20" color="var(--text-primary)" />
                      <p className="font-semibold text-lg mb-1" style={{ color: "var(--text-primary)" }}>No Reps Detected</p>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* --- BOTTOM ROW: Analytics Charts --- */}
            {summaryData && (
              <div className="space-y-8 pt-4">
                <div className="flex items-center gap-3">
                  <div className="h-8 w-1 bg-accent-teal rounded-full" />
                  <h2 className="text-2xl font-bold" style={{ color: "var(--text-primary)" }}>Analytics Dashboard</h2>
                </div>
                
                <HeroStats summary={summaryData} />
                
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  <div className="lg:col-span-2">
                    <FormChart data={summaryData.form_over_time} />
                  </div>
                  <div className="space-y-4">
                    <h3 className="text-sm font-semibold uppercase tracking-widest px-1" style={{ color: "var(--text-secondary)" }}>
                      Breakdown
                    </h3>
                    {summaryData.exercise_summaries.map((ex, i) => (
                      <ExerciseCard key={ex.name} exercise={ex} index={i} />
                    ))}
                  </div>
                </div>
              </div>
            )}
          </motion.div>

        )}
      </main>
    </div>
  );
}
