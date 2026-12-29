"""Compose the detector and sorting engine; frames are BGR arrays."""
from dataclasses import asdict
from time import perf_counter

# OpenCV uses BGR, rather than RGB.
COLORS = {
    "Recyclable": (136, 115, 13),
    "Organic": (48, 122, 45),
    "Hazardous": (40, 40, 190),
    "Residual": (115, 105, 100),
    "Uncertain": (0, 125, 225),
}

def process_frame(frame, detector, classifier):
    import cv2
    start = perf_counter()
    detections = detector.detect(frame)
    annotated = frame.copy()
    rows = []
    height, width = frame.shape[:2]
    for item in detections:
        decision = classifier.classify(item.label, item.confidence)
        rows.append({**asdict(item), **asdict(decision)})
        x1, y1, x2, y2 = item.bbox
        x1, x2 = [max(0, min(width - 1, x)) for x in (x1, x2)]
        y1, y2 = [max(0, min(height - 1, y)) for y in (y1, y2)]
        color = COLORS[decision.category]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        caption = f"#{len(rows)} {item.label} {item.confidence:.0%} | {decision.category}"
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, .45, 1)
        tx = max(0, min(x1, width - tw - 8))
        ty = max(th + 5, y1 - 5)
        cv2.rectangle(annotated, (tx, ty-th-4),
                      (min(width-1, tx+tw+6), min(height-1, ty+baseline+2)), color, -1)
        cv2.putText(annotated, caption, (tx+3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    .45, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated, rows, (perf_counter() - start) * 1000
