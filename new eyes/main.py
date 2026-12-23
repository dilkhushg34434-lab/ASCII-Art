from pathlib import Path
import sys
import cv2
import numpy as np
import pygame

VIDEO_PATH = "god.mp4"
AUDIO_PATH = None  
COLS = 140
FONT_SIZE = 10
INTRO_SECONDS = 2.4
ASCII_CHARS = " .:-=+*#%@"

BASE_DIR = Path(__file__).resolve().parent


def resolve_path(path_str):
    p = Path(path_str)
    return p if p.is_absolute() else BASE_DIR / p


def load_frames(path, target_cols, char_w, char_h, max_w, max_h):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"Failed to open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or fps > 120:
        fps = 30.0

    ok, first = cap.read()
    if not ok:
        cap.release()
        sys.exit("No frames found in video.")

    vid_h, vid_w = first.shape[:2]
    cols = target_cols
    rows = max(1, int(cols * (vid_h / vid_w) * (char_w / char_h)))

    if cols * char_w > max_w or rows * char_h > max_h:
        scale = min(max_w / (cols * char_w), max_h / (rows * char_h))
        cols = max(20, int(cols * scale))
        rows = max(10, int(rows * scale))

    raw = []
    frame = first
    while True:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA)
        raw.append(small.astype(np.float32))
        ok, frame = cap.read()
        if not ok:
            break
    cap.release()

    stack = np.stack(raw, axis=0)
    lo, hi = np.percentile(stack, 5), np.percentile(stack, 95)
    span = max(hi - lo, 1.0)
    max_idx = len(ASCII_CHARS) - 1

    frames = [
        (np.clip((f - lo) / span, 0.0, 1.0) * max_idx).astype(np.int32)
        for f in raw
    ]
    return frames, fps, cols, rows


def build_char_surfaces(font):
    n = len(ASCII_CHARS) - 1
    return [
        font.render(ch, True, (shade, shade, shade))
        for i, ch in enumerate(ASCII_CHARS)
        for shade in (int(75 + 180 * (i / n)),)
    ]


def init_particles(grid, char_w, char_h, win_w, win_h):
    ys, xs = np.nonzero(grid)
    vals = grid[ys, xs].tolist()
    tx = (xs * char_w).astype(np.float32)
    ty = (ys * char_h).astype(np.float32)

    rng = np.random.default_rng()
    sx = rng.uniform(0, win_w, size=len(vals)).astype(np.float32)
    sy = rng.uniform(0, win_h, size=len(vals)).astype(np.float32)
    delays = rng.uniform(0.0, 0.45, size=len(vals)).astype(np.float32)
    return vals, sx, sy, tx, ty, delays


def main():
    pygame.init()
    info = pygame.display.Info()
    font = pygame.font.SysFont("consolas", FONT_SIZE, bold=True)
    char_w, char_h = font.size("A")

    frames, fps, cols, rows = load_frames(
        resolve_path(VIDEO_PATH),
        COLS,
        char_w,
        char_h,
        int(info.current_w * 0.85),
        int(info.current_h * 0.85),
    )

    win_w, win_h = cols * char_w, rows * char_h
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("ASCII Eyes")
    clock = pygame.time.Clock()
    char_surfaces = build_char_surfaces(font)

    has_audio = False
    if AUDIO_PATH:
        audio_file = resolve_path(AUDIO_PATH)
        if audio_file.exists():
            pygame.mixer.music.load(str(audio_file))
            pygame.mixer.music.play(-1)
            has_audio = True

    start_idx = next((i for i, f in enumerate(frames) if np.count_nonzero(f) > 50), 0)
    p_vals, sx, sy, tx, ty, delays = init_particles(frames[start_idx], char_w, char_h, win_w, win_h)

    intro_elapsed = 0.0
    intro_done = False
    frame_idx = start_idx
    paused = False
    video_acc = 0.0
    frame_step = 1.0 / fps

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    if has_audio:
                        pygame.mixer.music.pause() if paused else pygame.mixer.music.unpause()
                elif event.key == pygame.K_r:
                    p_vals, sx, sy, tx, ty, delays = init_particles(
                        frames[start_idx], char_w, char_h, win_w, win_h
                    )
                    intro_elapsed = 0.0
                    intro_done = False
                    frame_idx = start_idx
                    video_acc = 0.0

        screen.fill((0, 0, 0))

        if not intro_done:
            if not paused:
                intro_elapsed += dt
            duration = max(INTRO_SECONDS - 0.45, 0.5)
            t = np.clip((intro_elapsed - delays) / duration, 0.0, 1.0)
            ease = 1.0 - (1.0 - t) ** 3
            cx = (sx + (tx - sx) * ease).astype(np.int32).tolist()
            cy = (sy + (ty - sy) * ease).astype(np.int32).tolist()

            screen.blits(
                [(char_surfaces[v], (x, y)) for v, x, y in zip(p_vals, cx, cy)],
                doreturn=False,
            )
            if intro_elapsed >= INTRO_SECONDS:
                intro_done = True
        else:
            if not paused:
                video_acc += dt
                while video_acc >= frame_step:
                    video_acc -= frame_step
                    frame_idx = (frame_idx + 1) % len(frames)

            grid = frames[frame_idx]
            ys, xs = np.nonzero(grid)
            vals = grid[ys, xs].tolist()
            px = (xs * char_w).tolist()
            py = (ys * char_h).tolist()

            screen.blits(
                [(char_surfaces[v], (x, y)) for v, x, y in zip(vals, px, py)],
                doreturn=False,
            )

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()