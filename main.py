import cv2
import mediapipe as mp
import numpy as np


class SmileDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # LANDMARKS
        self.left_corner = 61
        self.right_corner = 291
        self.upper_pts = [13, 14, 0]
        self.lower_pts = [17, 87, 178]

        # BASELINE STORAGE
        self.baseline_ready = False
        self.baseline_frames = 50
        self.collected = 0

        self.base_ratio = []
        self.base_curvature = []
        self.base_lift = []

    # ---------- UTILITIES ----------
    def dist(self, p1, p2, w, h):
        return np.sqrt(((p1.x - p2.x) * w)**2 + ((p1.y - p2.y) * h)**2)

    def mouth_height(self, lm, w, h):
        vals = []
        for u in self.upper_pts:
            for l in self.lower_pts:
                vals.append(self.dist(lm[u], lm[l], w, h))
        return np.mean(vals)

    def curvature(self, lm, w, h):
        UL = lm[13]  # upper lip mid
        left = lm[self.left_corner]
        right = lm[self.right_corner]
        mid_x = (left.x + right.x) / 2
        mid_y = (left.y + right.y) / 2
        mid = type(UL)(x=mid_x, y=mid_y, z=0)
        return self.dist(UL, mid, w, h)

    def corner_lift(self, lm, w, h):
        left = lm[self.left_corner]
        right = lm[self.right_corner]
        center = lm[0]
        left_l = (center.y - left.y) * h
        right_l = (center.y - right.y) * h
        return (left_l + right_l) / 2

    # ---------- CALIBRATION ----------
    def update_baseline(self, r, c, l):
        self.base_ratio.append(r)
        self.base_curvature.append(c)
        self.base_lift.append(l)

        self.collected += 1

        if self.collected >= self.baseline_frames:
            self.baseline_ready = True
            print("\n✔ Neutral baseline established.\n")

    # ---------- CLASSIFICATION ----------
    def classify_with_baseline(self, r, c, l):
        # Mean neutral values
        br = np.mean(self.base_ratio)
        bc = np.mean(self.base_curvature)
        bl = np.mean(self.base_lift)

        # Differences from baseline
        dr = r - br
        dc = c - bc
        dl = l - bl

        # Weighted fusion score (based on research paper idea)
        score = (0.45 * np.tanh(dr / 1.2) +
                 0.35 * np.tanh(dc / 10) +
                 0.20 * np.tanh(dl / 6))

        # 0–1 normalization
        score = (score + 1) / 2

        if score > 0.75:
            return "Broad Smile", score
        if score > 0.55:
            return "Moderate Smile", score
        if score > 0.40:
            return "Slight Smile", score
        return "Neutral", score

    # ---------- PROCESS FRAME ----------
    def process(self, frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            cv2.putText(frame, "NO FACE", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            return frame

        lm = results.multi_face_landmarks[0].landmark

        # Metrics
        width = self.dist(lm[self.left_corner], lm[self.right_corner], w, h)
        height = self.mouth_height(lm, w, h)
        ratio = width / (height + 1e-6)

        curv = self.curvature(lm, w, h)
        lift = self.corner_lift(lm, w, h)

        # ---------- CALIBRATION ----------
        if not self.baseline_ready:
            self.update_baseline(ratio, curv, lift)
            cv2.putText(frame, f"CALIBRATING {self.collected}/{self.baseline_frames}",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2)
            return frame

        # After baseline → classify
        smile, score = self.classify_with_baseline(ratio, curv, lift)

        # ---------- DISPLAY ----------
        y = 30
        cv2.putText(frame, f"ratio: {ratio:.2f}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y += 30
        cv2.putText(frame, f"curvature: {curv:.2f}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y += 30
        cv2.putText(frame, f"lift: {lift:.2f}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y += 30
        cv2.putText(frame, f"score: {score:.2f}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y += 40
        cv2.putText(frame, f"Smile: {smile}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3)

        return frame


def main():
    cap = cv2.VideoCapture(0)
    det = SmileDetector()

    while True:
        ret, f = cap.read()
        if not ret:
            break

        f = det.process(f)
        cv2.imshow("Smile Detector (Neutral Calibrated)", f)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

