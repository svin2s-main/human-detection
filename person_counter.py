import os
import cv2
import numpy as np
import time
from ultralytics import YOLO

# --- CONFIGURATION ---
ENGINE_PATH = "visdrone_person.engine"
VIDEO_PATH = "test.mp4"
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
PERSON_CLASS_ID = 0
TRACKER_CONFIG = "custom_bytetrack.yaml"

# --- Smart Re-ID Settings ---
MAX_REID_DISTANCE = 80.0   # Maximum distance (in pixels) to reconnect lost IDs
MAX_REID_TIME = 3.0        # Time buffer for lost tracks (in seconds)

roi_pts = []
drawing_done = False
window_name = "TensorRT Person Counter (Smart Re-ID)"

def draw_roi_callback(event, x, y, flags, param):
    global roi_pts, drawing_done
    if drawing_done:
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        roi_pts.append((x, y))
        print(f"📍 Zone point added: ({x}, {y})")

    elif event == cv2.EVENT_RBUTTONDOWN:
        if len(roi_pts) >= 3:
            drawing_done = True
            print("✅ ROI Zone closed successfully!")
        else:
            print("⚠️ Please draw at least 3 points to form a valid zone!")

def is_point_in_polygon(point, polygon):
    if len(polygon) < 3:
        return False
    pt = np.array(point, dtype=np.float32)
    poly = np.array(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0

def run_person_counter(video_file=VIDEO_PATH):
    global roi_pts, drawing_done

    if not os.path.exists(video_file):
        print(f"❌ Video file not found: '{video_file}'")
        return

    print("🚀 Loading TensorRT Engine and initializing Smart Re-ID...")
    model = YOLO(ENGINE_PATH, task="detect")

    cap = cv2.VideoCapture(video_file)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    cv2.setMouseCallback(window_name, draw_roi_callback)

    tracked_persons_in_zone = set()

    # Active and lost track buffers
    active_tracks = {}
    lost_tracks = {}
    id_alias_map = {}

    while cap.isOpened():
        ret, frame = cap.read()
        current_time = time.time()
        
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        results = model.track(
            source=frame,
            persist=True,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            classes=[PERSON_CLASS_ID],
            tracker=TRACKER_CONFIG,
            verbose=False,
            device=0
        )

        current_frame_ids = set()
        current_zone_count = 0

        if results and len(results) > 0:
            res = results[0]
            boxes = res.boxes

            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    raw_id = int(box.id[0]) if box.id is not None else None
                    if raw_id is None:
                        continue

                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = xyxy

                    # Bottom-center coordinate (feet position)
                    bottom_x = int((x1 + x2) / 2)
                    bottom_y = int(y2)

                    # --- Smart Re-ID Logic ---
                    if raw_id in id_alias_map:
                        final_id = id_alias_map[raw_id]
                    else:
                        final_id = raw_id
                        best_match_id = None
                        min_dist = MAX_REID_DISTANCE

                        for lost_id, (lx, ly, lost_time) in list(lost_tracks.items()):
                            if current_time - lost_time <= MAX_REID_TIME:
                                dist = np.sqrt((bottom_x - lx) ** 2 + (bottom_y - ly) ** 2)
                                if dist < min_dist:
                                    min_dist = dist
                                    best_match_id = lost_id

                        if best_match_id is not None:
                            final_id = best_match_id
                            id_alias_map[raw_id] = final_id
                            del lost_tracks[best_match_id]
                            print(f"🔄 Reconnected ID: {raw_id} -> {final_id} (Distance: {min_dist:.1f}px)")

                    active_tracks[final_id] = (bottom_x, bottom_y, current_time)
                    current_frame_ids.add(final_id)

                    # Check ROI inclusion
                    in_zone = False
                    if len(roi_pts) >= 3:
                        in_zone = is_point_in_polygon((bottom_x, bottom_y), roi_pts)

                    if in_zone:
                        current_zone_count += 1
                        tracked_persons_in_zone.add(final_id)
                        color = (0, 255, 0)
                    else:
                        color = (0, 165, 255)

                    # Bounding Box & Feet point rendering
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.circle(frame, (bottom_x, bottom_y), 4, (0, 255, 255), -1)

                    label = f"ID: {final_id}"
                    cv2.putText(frame, label, (x1, max(y1 - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Move missing tracks to lost_tracks buffer
        for active_id, (ax, ay, atime) in list(active_tracks.items()):
            if active_id not in current_frame_ids:
                lost_tracks[active_id] = (ax, ay, current_time)
                del active_tracks[active_id]

        # Clean up expired lost tracks
        lost_tracks = {k: v for k, v in lost_tracks.items() if current_time - v[2] <= MAX_REID_TIME}

        # Draw ROI polygon
        if len(roi_pts) > 0:
            for pt in roi_pts:
                cv2.circle(frame, pt, 5, (0, 0, 255), -1)

            if len(roi_pts) >= 2:
                pts_arr = np.array(roi_pts, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts_arr], isClosed=drawing_done, color=(255, 255, 0), thickness=2)

                if drawing_done:
                    roi_overlay = frame.copy()
                    cv2.fillPoly(roi_overlay, [pts_arr], (255, 100, 0))
                    cv2.addWeighted(roi_overlay, 0.2, frame, 0.8, 0, frame)

        # Telemetry UI Overlay
        cv2.rectangle(frame, (10, 10), (380, 110), (0, 0, 0), -1)
        cv2.putText(frame, f"IN ZONE NOW: {current_zone_count}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"TOTAL PASSED: {len(tracked_persons_in_zone)}", (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        if not drawing_done:
            cv2.putText(frame, "CLICK TO DRAW ZONE", (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        cv2.imshow(window_name, frame)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            roi_pts = []
            drawing_done = False
            tracked_persons_in_zone.clear()
            active_tracks.clear()
            lost_tracks.clear()
            id_alias_map.clear()
            print("🔄 ROI zone and track histories reset.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_person_counter(VIDEO_PATH)