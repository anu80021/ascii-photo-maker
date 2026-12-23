
import cv2
import pygame
import numpy as np
import math
import os
import time

# ==================================================
# SETTINGS
# ==================================================

VIDEO = "eyes.mp4"

# Pixel detail
COLS = 220

# Animation
PLAYBACK_SPEED = 1.8
TARGET_FPS = 60

# Window size
WINDOW_WIDTH = 0.98
WINDOW_HEIGHT = 0.94

# Image size inside window
FIT_SCALE = 0.75

# Crop both eyes from source video
CROP_LEFT = 0.05
CROP_TOP = 0.02
CROP_RIGHT = 0.95
CROP_BOTTOM = 0.48

# Colour enhancement
GAMMA = 0.75
CONTRAST = 1.25
SATURATION = 1.35
BRIGHTNESS = 1.20

# LED pixels
PIXEL_SIZE = 1.3
GLOW = True
SCANLINES = False

BACKGROUND = (0, 0, 5)

# ==================================================
# CHECK VIDEO
# ==================================================

if not os.path.isfile(VIDEO):
    print("ERROR: eyes.mp4 not found!")
    print("Put eyes.mp4 in the same folder as ascii_eyes.py")
    raise SystemExit

# ==================================================
# INITIALIZE PYGAME
# ==================================================

pygame.init()

display_info = pygame.display.Info()

WIDTH = int(display_info.current_w * WINDOW_WIDTH)
HEIGHT = int(display_info.current_h * WINDOW_HEIGHT)

screen = pygame.display.set_mode(
    (WIDTH, HEIGHT),
    pygame.RESIZABLE
)

pygame.display.set_caption("MULTICOLOUR HUMAN EYES LED")

clock = pygame.time.Clock()

# ==================================================
# LOAD VIDEO
# ==================================================

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():
    print("ERROR: Cannot open eyes.mp4")
    pygame.quit()
    raise SystemExit

source_fps = cap.get(cv2.CAP_PROP_FPS)

if source_fps <= 0 or source_fps > 120:
    source_fps = 30

video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("Video resolution:", video_w, "x", video_h)
print("Video FPS:", source_fps)

# ==================================================
# CROP BOTH EYES
# ==================================================

x1 = int(video_w * CROP_LEFT)
y1 = int(video_h * CROP_TOP)

x2 = int(video_w * CROP_RIGHT)
y2 = int(video_h * CROP_BOTTOM)

crop_w = max(1, x2 - x1)
crop_h = max(1, y2 - y1)

ROWS = max(1, int(COLS * crop_h / crop_w))

small_color = np.zeros(
    (ROWS, COLS, 3),
    dtype=np.uint8
)

print("Crop resolution:", crop_w, "x", crop_h)

# ==================================================
# FIT IMAGE TO WINDOW
# ==================================================

def update_dimensions():

    global display_w, display_h
    global offset_x, offset_y
    global cell_w, cell_h

    scale = min(
        WIDTH / crop_w,
        HEIGHT / crop_h
    ) * FIT_SCALE

    display_w = max(1, int(crop_w * scale))
    display_h = max(1, int(crop_h * scale))

    offset_x = (WIDTH - display_w) // 2
    offset_y = (HEIGHT - display_h) // 2

    cell_w = display_w / COLS
    cell_h = display_h / ROWS


update_dimensions()

# ==================================================
# GAMMA CORRECTION
# ==================================================

gamma_table = np.array([
    min(
        255,
        int(((i / 255.0) ** GAMMA) * 255)
    )
    for i in range(256)
], dtype=np.uint8)

# ==================================================
# PROCESS ORIGINAL VIDEO COLOURS
# ==================================================

def process_frame(frame):

    # Crop the eye region
    cropped = frame[y1:y2, x1:x2]

    # Resize while preserving crop proportions
    resized = cv2.resize(
        cropped,
        (COLS, ROWS),
        interpolation=cv2.INTER_AREA
    )

    # OpenCV input is BGR.
    # Convert BGR to HSV for colour adjustment.
    hsv = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2HSV
    )

    hsv = hsv.astype(np.float32)

    # Adjust saturation
    hsv[:, :, 1] *= SATURATION

    # Improve brightness and contrast
    value = hsv[:, :, 2]

    value = cv2.LUT(
        np.clip(value, 0, 255).astype(np.uint8),
        gamma_table
    ).astype(np.float32)

    value = (value - 110) * CONTRAST + 110
    value *= BRIGHTNESS

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1], 0, 255
    )

    hsv[:, :, 2] = np.clip(
        value, 0, 255
    )

    hsv = hsv.astype(np.uint8)

    # IMPORTANT:
    # Convert HSV back to BGR, not RGB.
    # We will convert BGR to RGB only for Pygame.
    result_bgr = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )

    return result_bgr

# ==================================================
# DRAW MULTICOLOUR LED PIXELS
# ==================================================

def draw_pixels():

    screen.fill(BACKGROUND)

    current_time = pygame.time.get_ticks() / 1000

    for y in range(ROWS):

        for x in range(COLS):

            # Read original BGR pixel
            b, g, r = map(
                int,
                small_color[y, x]
            )

            # Convert BGR to RGB for Pygame
            brightness = (
                0.299 * r +
                0.587 * g +
                0.114 * b
            ) / 255.0

            if brightness < 0.025:
                continue

            px = int(
                offset_x + (x + 0.5) * cell_w
            )

            py = int(
                offset_y + (y + 0.5) * cell_h
            )

            # Subtle LED flicker
            flicker = (
                0.97 +
                0.03 * math.sin(
                    current_time * 8 +
                    x * 0.12 +
                    y * 0.10
                )
            )

            # Preserve natural source colours
            color = (
                max(0, min(255, int(r * flicker))),
                max(0, min(255, int(g * flicker))),
                max(0, min(255, int(b * flicker)))
            )

            radius = PIXEL_SIZE + brightness * 1.0

            # Soft glow
            if GLOW and brightness > 0.15:

                glow_color = (
                    int(color[0] * 0.20),
                    int(color[1] * 0.20),
                    int(color[2] * 0.20)
                )

                pygame.draw.circle(
                    screen,
                    glow_color,
                    (px, py),
                    int(radius + 3)
                )

            # Main LED pixel
            pygame.draw.circle(
                screen,
                color,
                (px, py),
                max(1, int(radius))
            )

            # Bright white reflections
            if brightness > 0.90:

                pygame.draw.circle(
                    screen,
                    (245, 250, 255),
                    (px, py),
                    1
                )

    # Optional scanlines
    if SCANLINES:

        for y in range(0, HEIGHT, 6):

            pygame.draw.line(
                screen,
                (0, 5, 10),
                (0, y),
                (WIDTH, y),
                1
            )

# ==================================================
# MAIN ANIMATION LOOP
# ==================================================

running = True
paused = False

frame_timer = 0.0
last_time = time.perf_counter()

print("MULTICOLOUR HUMAN EYES LED STARTED")

while running:

    now = time.perf_counter()

    delta = min(
        now - last_time,
        0.1
    )

    last_time = now

    # ----------------------------------------------
    # EVENTS
    # ----------------------------------------------

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.VIDEORESIZE:

            WIDTH = max(400, event.w)
            HEIGHT = max(300, event.h)

            screen = pygame.display.set_mode(
                (WIDTH, HEIGHT),
                pygame.RESIZABLE
            )

            update_dimensions()

        elif event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            elif event.key == pygame.K_SPACE:
                paused = not paused

            elif event.key == pygame.K_f:

                pygame.display.toggle_fullscreen()

                display_info = pygame.display.Info()

                WIDTH = display_info.current_w
                HEIGHT = display_info.current_h

                update_dimensions()

    # ----------------------------------------------
    # VIDEO PLAYBACK
    # ----------------------------------------------

    if not paused:

        frame_timer += delta * PLAYBACK_SPEED

        frame_duration = 1.0 / source_fps

        while frame_timer >= frame_duration:

            success, frame = cap.read()

            if not success:

                # Restart video at the beginning
                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )

                success, frame = cap.read()

                if not success:
                    running = False
                    break

            small_color = process_frame(frame)

            frame_timer -= frame_duration

    if not running:
        break

    # ----------------------------------------------
    # RENDER
    # ----------------------------------------------

    draw_pixels()

    pygame.display.flip()

    clock.tick(TARGET_FPS)

# ==================================================
# EXIT
# ==================================================

cap.release()
pygame.quit()

print("ANIMATION CLOSED")
