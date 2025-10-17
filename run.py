#!/usr/bin/env python3
import os
import time
import argparse
import cv2
import pandas as pd
from ultralytics import YOLO
from tracker import Tracker


def main():
    parser = argparse.ArgumentParser(description="Vehicle speed estimation with YOLOv8")
    parser.add_argument("--video", default="highway_mini.mp4", help="Path to input video")
    parser.add_argument("--weights", default=None, help="Path to YOLOv8 weights (defaults to yolov8s.pt if present, else yolov8n.pt)")
    parser.add_argument("--out", default="output.mp4", help="Output video path")
    parser.add_argument("--frame-width", type=int, default=1020, help="Output frame width")
    parser.add_argument("--frame-height", type=int, default=500, help="Output frame height")
    parser.add_argument("--save-frames", action="store_true", help="Save annotated frames to detected_frames/")
    parser.add_argument("--display", action="store_true", help="Display frames in a window while processing")
    parser.add_argument("--hold-secs", type=float, default=3.0, help="Seconds to keep speed box visible after detection")
    parser.add_argument(
        "--classes",
        default="car,truck,bus,motorcycle,bicycle",
        help="Comma-separated classes to include (e.g., 'car,truck,bus,motorcycle,bicycle' or 'all')",
    )
    args = parser.parse_args()

    frame_size = (args.frame_width, args.frame_height)

    if args.save_frames and not os.path.exists("detected_frames"):
        os.makedirs("detected_frames")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.video}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.out, fourcc, 20.0, frame_size)

    weights = args.weights
    if weights is None:
        weights = "yolov8s.pt" if os.path.exists("yolov8s.pt") else "yolov8n.pt"

    model = YOLO(weights)
    class_list = [model.names[i] for i in sorted(model.names.keys())]

    # Prepare allowed classes (case-insensitive) with simple synonyms
    synonyms = {
        "bike": "bicycle",
        "motorbike": "motorcycle",
        "motorcycle": "motorcycle",
        "bicycle": "bicycle",
        "car": "car",
        "truck": "truck",
        "bus": "bus",
    }
    if args.classes.strip().lower() == "all":
        allowed_classes = set([name.lower() for name in class_list])
    else:
        raw = [s.strip().lower() for s in args.classes.split(",") if s.strip()]
        allowed_classes = set([synonyms.get(s, s) for s in raw])

    tracker = Tracker()
    count = 0

    red_line_y = 198
    blue_line_y = 268
    offset = 6

    down = {}
    up = {}
    counter_down = []
    counter_up = []
    # id -> {"until": timestamp, "speed": int(km/h), "bbox": (x,y,w,h)}
    display_info = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            count += 1

            frame = cv2.resize(frame, frame_size)

            results = model.predict(frame, verbose=False)
            a = results[0].boxes.data
            try:
                a = a.detach().cpu().numpy()
            except Exception:
                # Handle cases where there are no boxes
                a = []
            px = pd.DataFrame(a).astype("float") if len(a) else pd.DataFrame(columns=range(6))

            detections = []
            classes_by_bbox = {}
            for _, row in px.iterrows():
                x1 = int(row[0]); y1 = int(row[1]); x2 = int(row[2]); y2 = int(row[3])
                d = int(row[5]) if not pd.isna(row[5]) else -1
                if 0 <= d < len(class_list):
                    c = class_list[d].lower()
                    if c in allowed_classes:
                        w = x2 - x1; h = y2 - y1
                        detections.append([x1, y1, w, h])
                        classes_by_bbox[(x1, y1, w, h)] = c

            bbox_id = tracker.update(detections)

            for bbox in bbox_id:
                x3, y3, w, h, id = bbox
                cx = int(x3 + w / 2)
                cy = int(y3 + h / 2)

                # recover class for this bbox if available
                det_cls = classes_by_bbox.get((x3, y3, w, h), display_info.get(id, {}).get("cls"))

                # keep latest bbox for any active display entries
                if id in display_info:
                    display_info[id]["bbox"] = (x3, y3, w, h)
                    if det_cls is not None:
                        display_info[id]["cls"] = det_cls

                if red_line_y < (cy + offset) and red_line_y > (cy - offset):
                    down[id] = time.time()
                if id in down and blue_line_y < (cy + offset) and blue_line_y > (cy - offset):
                    elapsed_time = time.time() - down[id]
                    if counter_down.count(id) == 0 and elapsed_time > 0:
                        counter_down.append(id)
                        distance_m = 10
                        a_speed_ms = distance_m / elapsed_time
                        a_speed_kh = a_speed_ms * 3.6
                        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                        cv2.rectangle(frame, (x3, y3), (x3 + w, y3 + h), (0, 255, 0), 2)
                        label = f"{det_cls or ''} {id}".strip()
                        cv2.putText(frame, label, (x3, y3), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)
                        cv2.putText(frame, str(int(a_speed_kh)) + "Km/h", (x3 + w, y3 + h), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 255), 2)
                        # hold this display for a while
                        display_info[id] = {"until": time.time() + args.hold_secs, "speed": int(a_speed_kh), "bbox": (x3, y3, w, h), "cls": det_cls}

                if blue_line_y < (cy + offset) and blue_line_y > (cy - offset):
                    up[id] = time.time()
                if id in up and red_line_y < (cy + offset) and red_line_y > (cy - offset):
                    elapsed1_time = time.time() - up[id]
                    if counter_up.count(id) == 0 and elapsed1_time > 0:
                        counter_up.append(id)
                        distance1_m = 10
                        a_speed_ms1 = distance1_m / elapsed1_time
                        a_speed_kh1 = a_speed_ms1 * 3.6
                        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
                        cv2.rectangle(frame, (x3, y3), (x3 + w, y3 + h), (0, 255, 0), 2)
                        label = f"{det_cls or ''} {id}".strip()
                        cv2.putText(frame, label, (x3, y3), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)
                        cv2.putText(frame, str(int(a_speed_kh1)) + "Km/h", (x3 + w, y3 + h), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 255), 2)
                        # hold this display for a while
                        display_info[id] = {"until": time.time() + args.hold_secs, "speed": int(a_speed_kh1), "bbox": (x3, y3, w, h), "cls": det_cls}

            text_color = (0, 0, 0)
            yellow_color = (0, 255, 255)
            red_color = (0, 0, 255)
            blue_color = (255, 0, 0)

            cv2.rectangle(frame, (0, 0), (250, 90), yellow_color, -1)
            cv2.line(frame, (172, red_line_y), (774, red_line_y), red_color, 2)
            cv2.putText(frame, "Red Line", (172, red_line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
            cv2.line(frame, (8, blue_line_y), (927, blue_line_y), blue_color, 2)
            cv2.putText(frame, "Blue Line", (8, blue_line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
            cv2.putText(frame, "Going Down - " + str(len(counter_down)), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)
            cv2.putText(frame, "Going Up - " + str(len(counter_up)), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

            # draw any active held displays
            now_ts = time.time()
            expired = []
            for did, info in display_info.items():
                if now_ts > info["until"]:
                    expired.append(did)
                    continue
                bx, by, bw, bh = info.get("bbox", (None, None, None, None))
                if bx is None:
                    continue
                spd = info.get("speed", 0)
                cls_name = info.get("cls")
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                label = f"{cls_name or ''} {did}".strip()
                cv2.putText(frame, label, (bx, by), cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(frame, f"{int(spd)}Km/h", (bx + bw, by + bh), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 255), 2)
            for did in expired:
                display_info.pop(did, None)

            if args.save_frames:
                cv2.imwrite(f"detected_frames/frame_{count}.jpg", frame)

            out.write(frame)

            if args.display:
                try:
                    cv2.imshow("frames", frame)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                except Exception:
                    pass

    finally:
        cap.release()
        out.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
