from pathlib import Path
import argparse
import json
import time
from collections import Counter, deque

import cv2
import numpy as np

IMG_SIZE = 224


def load_interpreter(path, threads):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=path, num_threads=threads)
    it.allocate_tensors()
    return it


class HandCropper:
    def __init__(self, task_path=None, pad=0.35):
        try:
            import mediapipe as mp
        except ImportError:
            raise SystemExit("mediapipe is not installed. Run: pip install mediapipe")
        self.mp = mp
        self.pad = pad
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.mode = "solutions"
            self.det = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=1,
                min_detection_confidence=0.6, min_tracking_confidence=0.5)
        elif task_path:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
            self.mode = "tasks"
            opts = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=task_path),
                num_hands=1, running_mode=vision.RunningMode.IMAGE)
            self.det = vision.HandLandmarker.create_from_options(opts)
        else:
            raise SystemExit(
                "This mediapipe version needs a hand model file. Download "
                "hand_landmarker.task and pass --hand_model hand_landmarker.task")

    def box(self, bgr):

        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.mode == "solutions":
            res = self.det.process(rgb)
            if not res.multi_hand_landmarks:
                return None
            pts = res.multi_hand_landmarks[0].landmark
        else:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self.det.detect(img)
            if not res.hand_landmarks:
                return None
            pts = res.hand_landmarks[0]
        xs = [p.x * w for p in pts]
        ys = [p.y * h for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        side = max(max(xs) - min(xs), max(ys) - min(ys)) * (1 + 2 * self.pad)
        side = int(max(32, min(side, h, w)))
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        return x0, y0, side


def main():
    ap = argparse.ArgumentParser()
    ROOT = Path(__file__).resolve().parent.parent    # D:\ASL_Realtime
    ap.add_argument("--model", default=str(ROOT / "Model" / "asl_fp16.tflite"))
    ap.add_argument("--labels", default=str(ROOT / "Model" / "labels.json"))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--mediapipe", action="store_true",
                    help="crop the hand automatically instead of a fixed box")
    ap.add_argument("--hand_model", default=None,
                    help="hand_landmarker.task (only for newer mediapipe versions)")
    ap.add_argument("--conf", type=float, default=0.6,
                    help="minimum confidence for a frame to count")
    ap.add_argument("--smooth", type=int, default=7,
                    help="number of frames in the majority vote")
    ap.add_argument("--hold", type=float, default=1.2,
                    help="seconds a sign must be held to be added to the text")
    ap.add_argument("--no_mirror", action="store_true")
    args = ap.parse_args()

    labels = json.load(open(args.labels))
    it = load_interpreter(args.model, args.threads)
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    if inp["dtype"] != np.float32:
        raise SystemExit("This script expects a float32-input model "
                         "(FP32, FP16 or dynamic-range INT8).")

    cropper = HandCropper(args.hand_model) if args.mediapipe else None

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Try --camera 1.")

    history = deque(maxlen=args.smooth)
    mirror = not args.no_mirror
    text = ""
    stable_label, stable_since, committed = None, time.time(), False
    fps, prev = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]


        if cropper is not None:
            box = cropper.box(frame)
        else:
            s = int(min(h, w) * 0.7)
            box = ((w - s) // 2, (h - s) // 2, s)


        conf = 0.0
        if box is not None:
            x0, y0, s = box
            roi = frame[y0:y0 + s, x0:x0 + s]
            roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            it.set_tensor(inp["index"], rgb[None].astype(np.float32))  # raw 0-255
            it.invoke()
            p = it.get_tensor(out["index"])[0]
            k = int(p.argmax())
            conf = float(p[k])
            history.append(k if conf >= args.conf else -1)
        else:
            history.append(-1)

        vote, count = Counter(history).most_common(1)[0]
        label = labels[vote] if (vote >= 0 and count >= len(history) // 2 + 1) else "..."

        now = time.time()
        if label != stable_label:
            stable_label, stable_since, committed = label, now, False
        elif not committed and label not in ("...", "nothing") \
                and now - stable_since >= args.hold:
            if label == "space":
                text += " "
            elif label == "del":
                text = text[:-1]
            else:
                text += label
            committed = True

        disp = frame.copy()
        if box is not None:
            cv2.rectangle(disp, (x0, y0), (x0 + s, y0 + s), (0, 255, 0), 2)
        if mirror:
            disp = cv2.flip(disp, 1)

        fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(disp, f"{label}  ({conf:.2f})", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(disp, f"{fps:.0f} FPS", (w - 150, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if label not in ("...", "nothing") and not committed:
            frac = min(1.0, (now - stable_since) / args.hold)
            cv2.rectangle(disp, (20, 60), (20 + int(200 * frac), 70), (0, 200, 255), -1)
        cv2.rectangle(disp, (0, h - 55), (w, h), (0, 0, 0), -1)
        cv2.putText(disp, text[-40:] or "(hold a sign to type)", (20, h - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow("ASL recognition  (q quit, c clear, m mirror)", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            text = ""
        elif key == ord("m"):
            mirror = not mirror

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
