# Memory Optimization Plan

The current memory usage (9GB+) is unexpectedly high for a BiLSTM and MediaPipe-based system. This implements several aggressive optimizations to bring resource consumption down to under 2GB.

## 1. Lazy Loading & Resource Management
Currently, the server loads PyTorch models and MediaPipe assets globally upon startup. 
- **Change**: Moved initialization into a lazy loader (`_ensure_resources_loaded`) that only triggers when a workout session is actually started.
- **Cleanup**: Implemented explicit resource releasing (`pose.close()`, `cap.release()`, `gc.collect()`) when a session ends to free RAM immediately.

## 2. MediaPipe Complexity Reduction
Running `model_complexity=1` (Full) provides slightly better accuracy but uses significantly more RAM and CPU than `model_complexity=0` (Lite).
- **Change**: Switched to `model_complexity=0` (Lite). For workout tracking like squats and curls, the Lite model is extremely efficient and more than accurate enough.

## 3. PyTorch Thread & Memory Control
PyTorch's default settings can be memory-heavy on Windows.
- **Change**: Restricted to `torch.set_num_threads(1)` (as a small BiLSTM doesn't need more).
- **Change**: Using `torch.inference_mode()` (instead of `no_grad()`) for optimized inference.
- **Cache**: Forcing `gc.collect()` and `torch.cuda.empty_cache()` after loading the model.

## 4. Environment Cleanup (Suggested)
The `requirements.txt` includes many heavy libraries (Pandas, Jupyter, TensorBoard, WandB) which are great for training but not needed for the runtime server. Removing these from the production environment can save an additional ~2GB of RAM overhead.

## 5. System Health Check
- **Orphaned Processes**: Ensure there are no old Python instances running in the background. Use `taskkill /f /im python.exe` (WARNING: This kills all python processes).
- **Frontend Source**: Check the frontend terminal as well; large node_modules or source maps can sometimes consume several GBs during development.
