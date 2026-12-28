import cv2
import numpy as np
from ultralytics import YOLO

# Use the segmentation model so we get exact object shapes, not just boxes
model = YOLO("yolov8n-seg.pt")

# Simple keyword-to-object priority map (expand this or plug in an LLM API later!)
SCENARIO_PRIORITIES = {
    "locked": ["key", "card", "hairpin", "paperclip", "scissors", "knife", "person", "cell phone"],
    "spill": ["towel", "paper towel", "sponge", "napkin", "cup", "bottle", "bowl"],
    "dark": ["cell phone", "lamp", "flashlight", "laptop", "tv"],
    "cut": ["scissors", "knife", "fork", "spoon", "card"],
    "bored": ["book", "laptop", "cell phone", "remote", "cup", "ball", "keyboard"],
    "thirsty": ["bottle", "cup", "wine glass", "mug", "bowl", "sink"],
    "messy": ["backpack", "handbag", "suitcase", "box", "chair", "book", "bottle"],
    "fix": ["scissors", "knife", "tape", "bottle", "spoon", "fork", "book"],
}

def get_priority_list(issue_text):
    issue_lower = issue_text.lower()
    for keyword, items in SCENARIO_PRIORITIES.items():
        if keyword in issue_lower:
            return items
    # Default fallback: highlight common useful everyday objects
    return ["cell phone", "scissors", "bottle", "cup", "book", "laptop", "backpack", "chair"]

def create_polka_dot_pattern(height, width, dot_radius=12, spacing=36):
    # Pure bright red background (BGR: 0, 0, 255)
    pattern = np.zeros((height, width, 3), dtype=np.uint8)
    pattern[:] = (0, 0, 255)
    # Offset grid of black polka dots
    for row, y in enumerate(range(0, height + spacing, spacing)):
        offset = (spacing // 2) if (row % 2 == 1) else 0
        for x in range(0, width + spacing, spacing):
            cv2.circle(pattern, (x + offset, y), dot_radius, (10, 10, 10), -1, lineType=cv2.LINE_AA)
    return pattern

def main():
    issue = input("Enter your issue or scenario (e.g., 'I spilled water', 'I am locked out'): ").strip()
    priority_objects = get_priority_list(issue)
    print(f"\n[Lucky Charm Active] Scanning for: {priority_objects}")
    print("Press 'q' to quit, or 'n' to enter a new scenario.\n")

    cap = cv2.VideoCapture(0)
    polka_pattern = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        if polka_pattern is None or polka_pattern.shape[:2] != (h, w):
            polka_pattern = create_polka_dot_pattern(h, w, dot_radius=10, spacing=32)

        # Turn the entire background grayscale (and slightly darker for drama)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        output = cv2.convertScaleAbs(output, alpha=0.82, beta=-10)

        results = model(frame, verbose=False)[0]

        if results.masks is not None and results.boxes is not None:
            detected_items = []
            for i, box in enumerate(results.boxes):
                conf = float(box.conf[0])
                if conf < 0.45:
                    continue
                label = results.names[int(box.cls[0])]
                # Rank by scenario priority (lower index = higher priority)
                rank = priority_objects.index(label) if label in priority_objects else 999
                detected_items.append((rank, -conf, i, label, box))

            # Sort so #1 priority object is processed first
            detected_items.sort(key=lambda x: (x[0], x[1]))

            # Keep top 3 priority objects to avoid cluttering the screen
            for order, (rank, neg_conf, idx, label, box) in enumerate(detected_items[:3], start=1):
                mask = results.masks.data[idx].cpu().numpy()
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
                binary_mask = (mask > 0.5).astype(np.uint8) * 255

                # Create a soft glowing red aura around the silhouette
                glow_mask = cv2.GaussianBlur(binary_mask, (25, 25), 0)
                glow_alpha = (glow_mask.astype(np.float32) / 255.0)[..., None] * (0.65 if order == 1 else 0.35)
                red_layer = np.zeros_like(output)
                red_layer[:] = (0, 0, 255)
                output = (output * (1 - glow_alpha) + red_layer * glow_alpha).astype(np.uint8)

                # Fill the exact silhouette with the red & black polka-dot pattern
                # #1 priority gets full bright intensity; #2 and #3 are slightly blended
                blend = 0.92 if order == 1 else (0.70 if order == 2 else 0.50)
                obj_mask_3ch = (binary_mask > 0)[..., None]
                blended_pattern = cv2.addWeighted(polka_pattern, blend, output, 1 - blend, 0)
                output = np.where(obj_mask_3ch, blended_pattern, output)

                # Label with priority number (#1, #2, #3)
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                tag = f"#{order} {label.upper()}"
                cv2.putText(output, tag, (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.putText(output, f"ISSUE: {issue or 'General Scan'}", (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Lucky Charm Vision", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("n"):
            issue = input("\nEnter new issue or scenario: ").strip()
            priority_objects = get_priority_list(issue)
            print(f"[Lucky Charm Active] Scanning for: {priority_objects}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
