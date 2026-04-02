"""
Real-Time Face Recognition — with Camera Switcher
===================================================
Run:  python recognize.py

Menu:
  1. Register a new person
  2. Live face recognition
  3. List registered people
  4. Delete a person
  5. Switch / select camera
  6. Exit

Performance:
  ✓ Background thread for detection — main thread never blocks
  ✓ 0.25x scale for detection (fast)
  ✓ Press C during live view to cycle cameras on the fly

Dependencies:
  pip install opencv-python face_recognition numpy
  Linux: sudo apt install cmake build-essential libopenblas-dev liblapack-dev
"""

import cv2
import face_recognition
import numpy as np
import pickle, os, time, sys, threading
from collections import deque

# ── Config ────────────────────────────────────────────────────────────────────
ENCODINGS_FILE        = "known_faces.pkl"
CAM_INDEX_FILE        = "selected_cam.txt"
RECOGNITION_THRESHOLD = 0.48
DETECT_SCALE          = 0.2
DETECT_SLEEP          = 0.00

# ── CV2 colours ───────────────────────────────────────────────────────────────
C_GREEN  = (0, 210, 0)
C_RED    = (30, 30, 220)
C_YELLOW = (0, 210, 255)
C_CYAN   = (230, 200, 0)
C_WHITE  = (255, 255, 255)
C_GRAY   = (160, 160, 160)
FONT     = cv2.FONT_HERSHEY_DUPLEX

# ── Terminal colours ──────────────────────────────────────────────────────────
RST="\033[0m"; BLD="\033[1m"; TC="\033[96m"; TG="\033[92m"
TR="\033[91m"; TY="\033[93m"; DIM="\033[2m"


# ══════════════════════════════════════════════════════════════════════════════
#  Camera discovery
# ══════════════════════════════════════════════════════════════════════════════

def scan_cameras(max_test: int = 10) -> list[dict]:
    """
    Try camera indices 0..max_test-1.
    Return list of dicts: {index, width, height, fps, label}
    """
    found = []
    print(f"\n  {TY}Scanning for cameras …{RST}  ", end="", flush=True)
    for i in range(max_test):
        cap = cv2.VideoCapture(i)
        if cap is None or not cap.isOpened():
            cap.release()
            continue
        # Read one frame to confirm it's live
        ret, _ = cap.read()
        if ret:
            w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            found.append({"index": i, "width": w, "height": h,
                          "fps": fps, "label": f"Camera {i}"})
            print(f"✓", end="", flush=True)
        cap.release()
    print()
    return found


def load_cam_index() -> int:
    if os.path.exists(CAM_INDEX_FILE):
        try:
            return int(open(CAM_INDEX_FILE).read().strip())
        except Exception:
            pass
    return 0

def save_cam_index(idx: int):
    open(CAM_INDEX_FILE, "w").write(str(idx))


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap


# ══════════════════════════════════════════════════════════════════════════════
#  Storage
# ══════════════════════════════════════════════════════════════════════════════

def load_db():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE,"rb") as f:
            d = pickle.load(f)
        return d.get("encodings",[]), d.get("names",[])
    return [],[]

def save_db(encodings, names):
    with open(ENCODINGS_FILE,"wb") as f:
        pickle.dump({"encodings":encodings,"names":names},f)


# ══════════════════════════════════════════════════════════════════════════════
#  Terminal UI
# ══════════════════════════════════════════════════════════════════════════════

def clr(): os.system("cls" if os.name=="nt" else "clear")

def banner():
    clr()
    print(f"\n{TC}{BLD}╔══════════════════════════════════════════╗")
    print(f"║       🎥  Face Recognition System       ║")
    print(f"╚══════════════════════════════════════════╝{RST}\n")

def menu():
    _,names  = load_db()
    cam_idx  = load_cam_index()
    print(f"{DIM}  Registered: {len(names)}  →  {', '.join(names) or 'none'}{RST}")
    print(f"{DIM}  Active cam: Camera {cam_idx}{RST}\n")
    print(f"  {BLD}1.{RST}  📸  Register a new person")
    print(f"  {BLD}2.{RST}  🔍  Live face recognition")
    print(f"  {BLD}3.{RST}  📋  List registered people")
    print(f"  {BLD}4.{RST}  🗑   Delete a person")
    print(f"  {BLD}5.{RST}  📷  Switch camera")
    print(f"  {BLD}6.{RST}  ❌  Exit\n")

def ask(p):  return input(f"  {TC}▶{RST}  {p} ").strip()
def ok(m):   print(f"\n  {TG}✓{RST}  {m}")
def err(m):  print(f"\n  {TR}✗{RST}  {m}")
def info(m): print(f"\n  {TY}ℹ{RST}  {m}")


# ══════════════════════════════════════════════════════════════════════════════
#  Camera overlay helpers
# ══════════════════════════════════════════════════════════════════════════════

def draw_box(img,t,r,b,l,color,thick=2):
    cv2.rectangle(img,(l,t),(r,b),color,thick)

def draw_label(img,text,l,b,color):
    (tw,th),_ = cv2.getTextSize(text,FONT,0.58,1)
    cv2.rectangle(img,(l,b-2),(l+tw+10,b+th+8),color,cv2.FILLED)
    cv2.putText(img,text,(l+5,b+th+2),FONT,0.58,C_WHITE,1)

def draw_hud(img,lines,x=12,y0=40,dy=30):
    for i,(txt,col) in enumerate(lines):
        cv2.putText(img,txt,(x,y0+i*dy),FONT,0.60,col,1)

def progress_bar(img,cur,total,w):
    cv2.rectangle(img,(0,0),(w,7),(30,30,30),cv2.FILLED)
    cv2.rectangle(img,(0,0),(int(w*cur/max(total,1)),7),C_GREEN,cv2.FILLED)

def cam_badge(img, cam_idx, w):
    """Small badge in top-right showing which camera is active."""
    text = f"CAM {cam_idx}"
    (tw,th),_ = cv2.getTextSize(text,FONT,0.55,1)
    x = w - tw - 14
    cv2.rectangle(img,(x-4,6),(x+tw+8,th+16),(40,40,40),cv2.FILLED)
    cv2.rectangle(img,(x-4,6),(x+tw+8,th+16),C_CYAN,1)
    cv2.putText(img,text,(x,th+10),FONT,0.55,C_CYAN,1)


# ══════════════════════════════════════════════════════════════════════════════
#  Background detection thread
# ══════════════════════════════════════════════════════════════════════════════

class FaceDetector:
    def __init__(self, encodings, names):
        self.encodings     = encodings
        self.names         = names
        self._frame        = None
        self._frame_lock   = threading.Lock()
        self.results       = []
        self._results_lock = threading.Lock()
        self._stop         = threading.Event()
        self._thread       = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def push_frame(self, frame):
        with self._frame_lock:
            self._frame = frame

    def get_results(self):
        with self._results_lock:
            return list(self.results)

    def reload(self, encodings, names):
        self.encodings = encodings
        self.names     = names

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.is_set():
            with self._frame_lock:
                frame = self._frame
                self._frame = None
            if frame is None:
                time.sleep(0.005)
                continue

            small = cv2.resize(frame,(0,0),fx=DETECT_SCALE,fy=DETECT_SCALE)
            rgb   = cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb,model="hog")
            encs  = face_recognition.face_encodings(rgb,boxes)

            inv = 1.0 / DETECT_SCALE
            new_results = []
            for box,enc in zip(boxes,encs):
                label,color,conf = "Unknown",C_RED,0.0
                if self.encodings:
                    dists  = face_recognition.face_distance(self.encodings,enc)
                    best_i = int(np.argmin(dists))
                    best_d = float(dists[best_i])
                    conf   = max(0.0,1.0-best_d)
                    if best_d < RECOGNITION_THRESHOLD:
                        label = self.names[best_i]
                        color = C_GREEN
                t,r,b,l = (int(v*inv) for v in box)
                new_results.append((t,r,b,l,label,color,conf))

            with self._results_lock:
                self.results = new_results

            time.sleep(DETECT_SLEEP)


# ══════════════════════════════════════════════════════════════════════════════
#  5.  SWITCH CAMERA  (standalone menu option)
# ══════════════════════════════════════════════════════════════════════════════

def switch_camera():
    banner()
    print(f"  {BLD}──  Switch Camera  ──{RST}\n")
    current = load_cam_index()

    cameras = scan_cameras()
    if not cameras:
        err("No cameras detected.")
        return

    print(f"  Available cameras:\n")
    for cam in cameras:
        marker = f"  {TG}← active{RST}" if cam["index"] == current else ""
        print(f"    {BLD}{cam['index']}.{RST}  Camera {cam['index']}   "
              f"{cam['width']}×{cam['height']} @ {cam['fps']:.0f}fps{marker}")

    print()
    choice = ask(f"Enter camera number (Enter = keep Camera {current}):")
    if not choice:
        info(f"Keeping Camera {current}.")
        return

    if not choice.isdigit():
        err("Please enter a number.")
        return

    chosen = int(choice)
    indices = [c["index"] for c in cameras]
    if chosen not in indices:
        err(f"Camera {chosen} not available.")
        return

    save_cam_index(chosen)
    ok(f"Switched to Camera {chosen}. All future captures will use this camera.")


# ══════════════════════════════════════════════════════════════════════════════
#  Helper: cycle to next available camera (used during live view)
# ══════════════════════════════════════════════════════════════════════════════

def next_camera_index(current: int, cameras: list) -> int:
    indices = [c["index"] for c in cameras]
    if not indices:
        return current
    try:
        pos = indices.index(current)
    except ValueError:
        pos = -1
    return indices[(pos + 1) % len(indices)]


# ══════════════════════════════════════════════════════════════════════════════
#  1.  REGISTER
# ══════════════════════════════════════════════════════════════════════════════

def register():
    banner()
    print(f"  {BLD}──  Register New Person  ──{RST}\n")

    name = ask("Enter the person's name:").title()
    if not name: err("Name cannot be empty."); return

    n_str = ask(f"How many photos for '{name}'? (Enter = 15):")
    try:
        n_photos = int(n_str) if n_str else 15
        if n_photos < 1: raise ValueError
    except ValueError:
        info("Invalid — using 15."); n_photos = 15

    cam_idx = load_cam_index()
    info(f"Using Camera {cam_idx}. Change in menu option 5 to use a different camera.")
    info(f"Will auto-capture {n_photos} photos of '{name}'.\n")
    input(f"  {DIM}Press Enter when ready …{RST}")

    detector = FaceDetector([], [])
    cap      = open_camera(cam_idx)

    captured_encs = []
    last_cap_time = 0.0
    CAP_INTERVAL  = 0.40
    print(f"\n  {TG}Camera {cam_idx} open — auto-capturing …  Q = cancel{RST}\n")

    while len(captured_encs) < n_photos:
        ret, frame = cap.read()
        if not ret: break

        detector.push_frame(frame.copy())
        results  = detector.get_results()
        display  = frame.copy()
        now      = time.time()
        captured = len(captured_encs)

        if len(results) == 1 and (now - last_cap_time) >= CAP_INTERVAL:
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            t,r,b,l,_,_,_ = results[0]
            encs = face_recognition.face_encodings(rgb, [(t,r,b,l)])
            if encs:
                captured_encs.append(encs[0])
                last_cap_time = now
                captured = len(captured_encs)
                print(f"  📸  Captured {captured}/{n_photos}", end="\r", flush=True)

        for (t,r,b,l,_,_,_) in results:
            color  = C_GREEN if len(results)==1 else C_RED
            draw_box(display,t,r,b,l,color)
            status = f"Capturing… {captured}/{n_photos}" if len(results)==1 else "One face only"
            draw_label(display,status,l,t,color)

        progress_bar(display,captured,n_photos,display.shape[1])
        cam_badge(display,cam_idx,display.shape[1])
        draw_hud(display,[
            (f"Registering: {name}", C_CYAN),
            (f"Photos: {captured} / {n_photos}", C_YELLOW if captured<n_photos else C_GREEN),
            (f"Faces: {len(results)}", C_GREEN if len(results)==1 else C_RED),
            ("Q = cancel", C_GRAY),
        ])

        cv2.imshow("Register Face", display)
        if cv2.waitKey(1) & 0xFF == ord("q"): break

    detector.stop()
    cap.release()
    cv2.destroyAllWindows()
    print()

    if not captured_encs:
        err("No photos captured — cancelled.")
        return

    info(f"Averaging {len(captured_encs)} encodings…")
    avg = np.mean(captured_encs, axis=0)

    encodings, names = load_db()
    if name in names:
        encodings[names.index(name)] = avg
        info(f"Updated existing record for '{name}'.")
    else:
        encodings.append(avg); names.append(name)

    save_db(encodings, names)
    ok(f"'{name}' saved permanently! ({len(captured_encs)} photos averaged)")


# ══════════════════════════════════════════════════════════════════════════════
#  2.  LIVE RECOGNITION  — press C to cycle cameras on the fly
# ══════════════════════════════════════════════════════════════════════════════

def live_recognition():
    banner()
    print(f"  {BLD}──  Live Face Recognition  ──{RST}\n")

    encodings, names = load_db()
    if not encodings:
        err("No faces registered yet — use option 1 first.")
        return

    # Discover cameras once before opening stream
    cameras  = scan_cameras()
    if not cameras:
        err("No cameras detected.")
        return

    cam_idx  = load_cam_index()
    # Make sure saved index is still valid
    if cam_idx not in [c["index"] for c in cameras]:
        cam_idx = cameras[0]["index"]
        save_cam_index(cam_idx)

    info(f"Loaded {len(names)} person(s): {', '.join(names)}")
    info(f"Active camera: Camera {cam_idx}  ({len(cameras)} available)")
    info("Q = quit   R = reload faces   C = cycle camera\n")
    input(f"  {DIM}Press Enter to open camera …{RST}")

    detector = FaceDetector(encodings, names)
    cap      = open_camera(cam_idx)

    fps_buf = deque(maxlen=30)
    t_last  = time.perf_counter()

    # Small on-screen notification for camera switch
    switch_msg      = ""
    switch_msg_until = 0.0

    while True:
        ret, frame = cap.read()
        if not ret: break

        detector.push_frame(frame.copy())
        face_data = detector.get_results()
        display   = frame.copy()

        now     = time.perf_counter()
        fps_buf.append(1.0 / max(now - t_last, 1e-6))
        t_last  = now
        fps     = sum(fps_buf) / len(fps_buf)

        for (t,r,b,l,label,color,conf) in face_data:
            draw_box(display,t,r,b,l,color)
            tag = f"{label}  {conf*100:.1f}%" if label!="Unknown" else "Unknown"
            draw_label(display,tag,l,b,color)

        cam_badge(display, cam_idx, display.shape[1])

        draw_hud(display,[
            (f"FPS: {fps:.1f}", C_CYAN),
            (f"Faces: {len(face_data)}", C_YELLOW),
            (f"Registered: {len(names)}", C_GREEN),
            ("Q=quit  R=reload  C=switch cam", C_GRAY),
        ])

        # Temporary switch notification
        if time.time() < switch_msg_until:
            (tw,th),_ = cv2.getTextSize(switch_msg,FONT,0.75,2)
            cx = (display.shape[1]-tw)//2
            cy = display.shape[0]//2
            cv2.rectangle(display,(cx-12,cy-th-12),(cx+tw+12,cy+12),(0,0,0),cv2.FILLED)
            cv2.putText(display,switch_msg,(cx,cy),FONT,0.75,C_CYAN,2)

        cv2.imshow("Live Face Recognition — Q quit  C switch cam", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        elif key == ord("r"):
            encodings, names = load_db()
            detector.reload(encodings, names)
            print(f"\n  Reloaded — {len(names)} person(s)")

        elif key == ord("c"):
            # Cycle to next camera
            new_idx = next_camera_index(cam_idx, cameras)
            if new_idx == cam_idx:
                switch_msg = "Only one camera available"
            else:
                detector.stop()
                cap.release()

                cam_idx = new_idx
                save_cam_index(cam_idx)
                cap     = open_camera(cam_idx)

                detector = FaceDetector(encodings, names)
                fps_buf.clear()

                switch_msg = f"Switched to Camera {cam_idx}"
                print(f"\n  📷  {switch_msg}")

            switch_msg_until = time.time() + 2.5

    detector.stop()
    cap.release()
    cv2.destroyAllWindows()
    ok("Camera closed.")


# ══════════════════════════════════════════════════════════════════════════════
#  3.  LIST
# ══════════════════════════════════════════════════════════════════════════════

def list_people():
    banner()
    _,names = load_db()
    print(f"  {BLD}──  Registered People  ──{RST}\n")
    if not names: info("No one registered yet.")
    else:
        for i,n in enumerate(names,1):
            print(f"    {DIM}{i:>2}.{RST}  {n}")
    print()


# ══════════════════════════════════════════════════════════════════════════════
#  4.  DELETE
# ══════════════════════════════════════════════════════════════════════════════

def delete_person():
    banner()
    encodings,names = load_db()
    print(f"  {BLD}──  Delete a Person  ──{RST}\n")
    if not names: info("No one registered yet."); return

    for i,n in enumerate(names,1):
        print(f"    {i}.  {n}")

    choice = ask("\nEnter name or number to delete (Enter = cancel):")
    if not choice: return

    idx = None
    if choice.isdigit():
        n = int(choice)-1
        if 0 <= n < len(names): idx = n
    else:
        t = choice.title()
        if t in names: idx = names.index(t)

    if idx is None: err(f"'{choice}' not found."); return

    removed = names[idx]
    if ask(f"Delete '{removed}'? (y/N):").lower() == "y":
        encodings.pop(idx); names.pop(idx)
        save_db(encodings,names)
        ok(f"'{removed}' deleted.")
    else:
        info("Cancelled.")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    while True:
        banner(); menu()
        choice = ask("Choose an option (1–6):")

        if   choice == "1": register()
        elif choice == "2": live_recognition()
        elif choice == "3": list_people()
        elif choice == "4": delete_person()
        elif choice == "5": switch_camera()
        elif choice == "6":
            banner()
            print(f"  {TC}Goodbye! 👋{RST}\n")
            sys.exit(0)
        else:
            err("Invalid option — enter 1 to 6.")

        input(f"\n  {DIM}Press Enter to return to menu …{RST}")

if __name__ == "__main__":
    main()