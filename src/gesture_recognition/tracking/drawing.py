"""Color-coded landmark overlay from the existing HandNIMBLE demo."""
import cv2


def draw_hand(frame, landmarks, handedness_text):
    """Draw a clean, color-coded hand skeleton with soft highlights."""
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in landmarks
    ]

    # BGR palette: palm, thumb, index, middle, ring, little finger.
    groups = [
        ((64, 214, 255), [(0, 1), (1, 5), (5, 9), (9, 13),
                          (13, 17), (17, 0)]),
        ((255, 128, 80), [(1, 2), (2, 3), (3, 4)]),
        ((255, 90, 210), [(5, 6), (6, 7), (7, 8)]),
        ((90, 225, 120), [(9, 10), (10, 11), (11, 12)]),
        ((90, 170, 255), [(13, 14), (14, 15), (15, 16)]),
        ((210, 120, 255), [(17, 18), (18, 19), (19, 20)]),
    ]

    # A dark, wider stroke under each colored bone improves contrast.
    for color, connections in groups:
        for start_id, end_id in connections:
            cv2.line(frame, points[start_id], points[end_id],
                     (18, 24, 32), 8, cv2.LINE_AA)
            cv2.line(frame, points[start_id], points[end_id],
                     color, 4, cv2.LINE_AA)

    fingertip_ids = {4, 8, 12, 16, 20}
    for joint_id, point in enumerate(points):
        if joint_id in fingertip_ids:
            cv2.circle(frame, point, 13, (18, 24, 32), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 9, (245, 245, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 5, (80, 210, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, point, 8, (18, 24, 32), -1, cv2.LINE_AA)
            cv2.circle(frame, point, 5, (245, 245, 255), -1, cv2.LINE_AA)

    # Compact rounded-looking label near the wrist.
    wrist_x, wrist_y = points[0]
    label_origin = (wrist_x + 16, wrist_y + 30)
    (text_width, text_height), _ = cv2.getTextSize(
        handedness_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2
    )
    x, y = label_origin
    cv2.rectangle(
        frame,
        (x - 8, y - text_height - 8),
        (x + text_width + 8, y + 8),
        (18, 24, 32),
        -1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        handedness_text,
        label_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

