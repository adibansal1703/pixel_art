"""Little black and white stars build a picture you choose, then a slow splash of color brings it to life.

How to use it: see README.md
"""
import sys
import time
import wave
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

try:
    import winsound
except ImportError:            # not on Windows: everything still plays, just without the tune
    winsound = None

PHOTO = Path(__file__).with_name("photo.png")   # used if it is there; otherwise the tool asks for a picture
TUNE = Path(__file__).with_name("tune.wav")     # without this file everything plays silently
WINDOW = (1080, 600)
AREA = (950, 475)              # the most room the picture may take up in the window
STARS = 5000                   # about how many stars build the picture; fewer = chunkier
STAR = 1.3                     # star size compared with its grid square; smaller = more gap
VIVID = 1.1                    # strength of the colors; 1 = as in the photo
BEHIND = 0.75                  # brightness of the photo behind the colored stars; 0 = stars only

FLIGHT = 4.0                   # seconds each star takes to fly home
SWEEP = 3.0                    # seconds for the build to cross left to right
JITTER = 2.0                   # random extra delay, so they don't move in rows
SPLASH = 8.2                   # seconds for the color to spread over the finished picture
BURST = 1.6                    # seconds for the picture to fly apart on a replay
SWIRL = 90                     # how much the paths curve
TWINKLE = 1                    # sparkle strength once the picture is complete; 0 = off
TOTAL = FLIGHT + SWEEP + JITTER     # by now the picture is complete, in black and white ...
END = TOTAL + SPLASH                # ... and by now in full color

SLOW, FAST = 0.4, 2.0          # how far the tune can slow the stars down or speed them up
PHOTO_AT = 10.3                # second of the tune when the stars are all home: just before a long, held note


def smooth(p):
    """From 0 to 1 with a gentle start and stop."""
    p = np.clip(p, 0, 1)
    return p * p * p * (p * (p * 6 - 15) + 10)


class Assembly:
    def __init__(self, photo, seed=None):
        photo = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")   # phones save some photos sideways
        lit = photo.convert("L").point(lambda v: 255 if v > 40 else 0)
        photo = photo.crop(lit.getbbox())                                   # cuts off black bars, if there are any

        cols = int((STARS * photo.width / photo.height) ** 0.5)
        rows = max(round(cols * photo.height / photo.width), 1)
        cell = max(min(AREA[0] // cols, AREA[1] // rows), 1)                # size of each star's square on screen
        self.shape, self.cell = (rows, cols), cell
        small = np.asarray(photo.resize((cols, rows), Image.Resampling.BOX), float).reshape(-1, 3)
        large = np.asarray(photo.resize((cols * cell, rows * cell), Image.Resampling.LANCZOS), float)
        dark, bright = np.percentile(small @ (0.299, 0.587, 0.114), (1, 99))

        def develop(rgb):
            """How brightly each dot shines, stretched from dark to white, and its color at that brightness."""
            grey = rgb @ (0.299, 0.587, 0.114)
            light = 20 + 235 * np.clip((grey - dark) / max(bright - dark, 1), 0, 1) ** 0.85    # from 20, so dark stars show
            color = grey[..., None] + (rgb - grey[..., None]) * VIVID
            return light, np.clip(color * np.minimum(light / np.maximum(grey, 1), 3)[..., None], 0, 255)
        self.light, self.color = develop(small)
        self.behind = np.moveaxis(develop(large)[1], 2, 0).astype(np.float32) * BEHIND

        # How strongly a four-pointed star covers each dot of its square, from 0 to 1.
        size = round(cell * STAR)
        u = np.abs((np.arange(size * 8) + 0.5) / (size * 4) - 1) ** 0.62
        cover = (u[:, None] + u <= 1).reshape(size, 8, size, 8).mean((1, 3)) * 1.5
        y, x = np.nonzero(cover)
        self.dots = y * WINDOW[0] + x
        self.strength = np.minimum(cover[y, x], 1).astype(np.float32)

        # The picture sits in the middle, but high enough to leave room for the button below it.
        left = (WINDOW[0] - cols * cell) // 2
        top = min((WINDOW[1] - rows * cell) // 2, 495 - rows * cell)
        self.place = np.s_[top:top + rows * cell, left:left + cols * cell]
        row, self.col = np.divmod(np.arange(cols * rows), cols)
        self.home = np.stack([self.col * cell + left, row * cell + top], 1) - (size - cell) / 2
        self.limit = np.array(WINDOW) - size

        self.finished = []                                      # red, green and blue layers of the colored picture
        for channel in range(3):
            canvas = np.zeros(WINDOW[::-1], np.uint8)
            canvas[self.place] = self.behind[channel]
            self.paint(canvas, self.spots(self.home), self.color[:, channel])
            self.finished.append(canvas)
        self.shuffle(seed)

    def shuffle(self, seed=None):
        rng = np.random.default_rng(seed)
        n = len(self.home)
        self.start = rng.uniform((0, 0), self.limit, (n, 2))
        self.delay = self.col / self.shape[1] * SWEEP + rng.uniform(0, JITTER, n)
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.curve = rng.uniform(-SWIRL, SWIRL, n)
        self.pace = rng.uniform(0.9, 2.5, n)                    # how fast each star twinkles

        # The splash: when the color gets to each star, from 0 (where it lands) to 1. Its edge is ragged,
        # and a few drops fly ahead of it.
        spot = self.home[0] + rng.uniform(0.35, 0.65, 2) * (self.home[-1] - self.home[0])
        away = self.home - spot
        far = np.hypot(away[:, 0], away[:, 1]) + 1e-6
        angle = np.arctan2(away[:, 1], away[:, 0])
        ragged = sum(np.sin(k * angle + rng.uniform(0, 2 * np.pi)) / k for k in (2, 3, 5, 8))
        reach = far * (1 + 0.2 * ragged)
        reach /= reach.max()
        self.outward = away / far[:, None]
        self.drops = np.maximum(reach - 0.25 * rng.random(n) ** 8, 0)
        grid = Image.fromarray(reach.reshape(self.shape).astype(np.float32))
        self.flood = np.asarray(grid.resize((self.shape[1] * self.cell, self.shape[0] * self.cell),
                                            Image.Resampling.BILINEAR))

    def spots(self, pos):
        """Which dots of the window the stars at these positions cover."""
        x, y = np.clip(pos.round(), 0, self.limit).astype(int).T
        return ((y * WINDOW[0] + x)[:, None] + self.dots).ravel()

    def paint(self, canvas, spots, light):
        """Draw stars onto one layer. Where they overlap, the brighter one wins."""
        light = np.minimum(light, 255).astype(np.float32)[:, None] * self.strength
        np.maximum.at(canvas.ravel(), spots, light.astype(np.uint8).ravel())
        return Image.fromarray(canvas)

    def frame(self, t, clock, glow=0):
        """Draw one picture. From 0 to TOTAL the stars fly home, from there to END the color spreads,
        and below 0 (from -BURST, on a replay) everything flies apart again.
        clock keeps counting the whole time, and glow is how much the stars twinkle, 0 to 1."""
        pulse = np.sin(clock * self.pace + self.phase)          # a quarter of the stars flash now and then
        sparkle = np.where((pulse > 0) & (self.pace < 1.3), pulse ** 20, 0) * glow * TWINKLE
        if t >= END:                                            # from here on, only the flashes change
            lit = np.flatnonzero(sparkle > 0.02)
            spots, sparkle = self.spots(self.home[lit]), sparkle[lit]
            return Image.merge("RGB", [
                self.paint(layer.copy(), spots, self.color[lit, channel] * (1 + 0.7 * sparkle) + 80 * sparkle)
                for channel, layer in enumerate(self.finished)])

        p = np.full(len(self.home), (-t / BURST) ** 3) if t < 0 else smooth((t - self.delay) / FLIGHT)
        p = p[:, None]
        path = self.home - self.start
        pos = self.start + path * p
        spin = self.phase + clock * 2
        pos += np.stack([np.cos(spin), np.sin(spin)], 1) * 10 * (1 - p)     # floating while waiting
        if 0 <= t <= TOTAL:                                     # black and white, on a curved route home
            side = np.stack([-path[:, 1], path[:, 0]], 1) / (np.linalg.norm(path, axis=1)[:, None] + 1)
            pos += side * self.curve[:, None] * np.sin(np.pi * p)
            return self.paint(np.zeros(WINDOW[::-1], np.uint8), self.spots(pos), self.light + 12 * sparkle)

        if t < 0:                                               # the color fades as the picture flies apart
            wet, flood, crest = -t / BURST, (-t / BURST) ** 4, 0
        else:
            reached = (t - TOTAL) / SPLASH * 1.25               # each star takes the last quarter to color in
            wet = smooth((reached - self.drops) / 0.25)
            flood = smooth((reached - self.flood) / 0.25)
            crest = np.exp(-((reached - self.drops - 0.05) / 0.05) ** 2)    # the edge pushes stars and lights them up
            pos += self.outward * (crest * self.cell * 1.5)[:, None]
        spots, layers = self.spots(pos), []
        for channel in range(3):
            light = self.light * (1 - wet) + self.color[:, channel] * wet
            canvas = np.zeros(WINDOW[::-1], np.uint8)
            canvas[self.place] = self.behind[channel] * flood
            layers.append(self.paint(canvas, spots, light * (1 + 0.7 * sparkle) + (12 + 68 * wet) * sparkle + 110 * crest))
        return Image.merge("RGB", layers)


def choose_photo():
    """photo.png if it is next to this script; otherwise ask whoever is using the tool for a picture."""
    if PHOTO.exists():
        return PHOTO
    import tkinter as tk
    from tkinter import filedialog
    print("Choose a picture in the window that just opened.")
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)                           # or the question could open behind other windows
    path = filedialog.askopenfilename(parent=root, title="Choose a picture to build out of stars", filetypes=[
        ("Pictures", "*.jpg *.jpeg *.png *.webp *.bmp *.gif *.tif *.tiff"), ("All files", "*.*")])
    root.destroy()
    if not path:
        sys.exit("No picture chosen.")
    return path


def follow_tune():
    """Returns clock(seconds): how far the stars have got by that second of the tune.
    They speed up as the music swells, slow down when it pauses, and are all home at PHOTO_AT."""
    with wave.open(str(TUNE)) as file:
        rate, channels = file.getframerate(), file.getnchannels()
        sound = np.frombuffer(file.readframes(file.getnframes()), np.int16)
    block = rate // 20                                      # measure the loudness twenty times a second
    sound = sound[:len(sound) // (block * channels) * block * channels].reshape(-1, block * channels)
    loudness = np.sqrt((sound.astype(np.float32) ** 2).mean(1)) + 1
    loudness = np.convolve(np.pad(loudness, 4, mode="wrap"), np.ones(9) / 9, "valid")   # so nothing jerks
    speeds = np.clip((loudness / loudness.mean()) ** 3, SLOW, FAST)     # ** 3 makes the swells stand out
    at = np.arange(len(speeds) + 1) * block / rate
    moved = np.append(0, np.cumsum(speeds)) * block / rate

    def clock(seconds):
        return seconds // at[-1] * moved[-1] + np.interp(seconds % at[-1], at, moved)     # the tune repeats
    scale = TOTAL / clock(PHOTO_AT)
    return lambda seconds: clock(seconds) * scale


def play_sound(path):
    """Loop a sound file in the background, or stop the sound if path is None."""
    try:
        winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_LOOP)
    except RuntimeError:
        pass                                                # no speakers: the stars still play


def show(art, close_after=None):
    """Play in a window, with the tune if there is one. Returns the number of frames drawn."""
    import tkinter as tk
    from PIL import ImageTk
    tune = str(TUNE) if winsound and TUNE.exists() else None
    stars = follow_tune() if tune else None
    root = tk.Tk()
    root.title("Pixel art")
    root.configure(bg="black")
    root.resizable(False, False)
    photo = ImageTk.PhotoImage(art.frame(0, 0).convert("RGB"))
    picture = tk.Label(root, image=photo, bd=0)
    picture.pack()

    last = time.perf_counter()
    t, clock, glow, frames, running, loud, tune_began = 0, 0, 0, 0, True, False, None

    def music(on):
        """Start the tune from its beginning, or stop it."""
        nonlocal tune_began
        play_sound(tune if on else None)
        tune_began = time.perf_counter() if on else None

    def tick():
        nonlocal last, t, clock, glow, frames, running
        now = time.perf_counter()
        step = now - last
        if tune_began:                                      # the stars keep to the tune, even if the computer is slow
            step = stars(now - tune_began) - stars(max(last - tune_began, 0))
        last = now
        if t < 0 <= t + step and loud:
            music(True)                                     # on a replay, the tune starts when the stars do
        t, clock = min(t + step, END), clock + step
        glow = min(max(glow + step / (1.5 if t >= TOTAL else -0.4), 0), 1)      # twinkle fades in, or out
        photo.paste(art.frame(t, clock, glow))
        frames += 1
        if t >= END and running:
            running = False
            again.place(relx=0.5, rely=0.88, anchor="center")
        root.after(5, tick)

    def replay(_event=None):
        nonlocal t, running
        if running:
            return
        running = True
        again.place_forget()
        art.shuffle()
        t = -BURST
        if loud:
            music(False)                                    # quiet while the picture flies apart

    def switch_sound(_event=None):
        nonlocal loud
        loud = not loud
        speaker.config(text="Sound: on" if loud else "Sound: off")
        if t >= 0 or not loud:                              # mid-burst, tick() starts the tune a moment later
            music(loud)

    def button(text, action):
        box = tk.Label(root, text=text, font=("Courier New", 12), fg="white", bg="black", padx=16, pady=8,
                       highlightthickness=1, highlightbackground="#8a8a8a", cursor="hand2")
        box.bind("<Button-1>", action)
        return box

    again = button("Play again", replay)                    # appears once the picture is in full color
    speaker = button("Sound: off", switch_sound)
    if tune:
        speaker.place(relx=1, x=-16, rely=0.88, anchor="e")
        root.bind("s", switch_sound)
        root.bind("S", switch_sound)
        switch_sound()

    picture.bind("<Button-1>", replay)
    root.bind("<space>", replay)
    root.bind("<Escape>", lambda _event: root.destroy())
    if close_after:
        root.after(int(close_after * 1000), root.destroy)
    root.after(10, tick)
    root.mainloop()
    if tune:
        play_sound(None)
    return frames


def save_gif(art, out, fps=10, twinkle=2):
    # A GIF holds 256 colors: 240 from the finished picture and 16 greys for the stars, the same in every frame.
    colors = art.frame(END, END).quantize(240).getpalette()[:240 * 3]
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors + [v for grey in np.linspace(0, 255, 16, dtype=int).tolist() for v in [grey] * 3])
    frames = []
    for t in np.arange(0, END + twinkle, 1 / fps):
        frame = art.frame(min(t, END), t, min(max(t - TOTAL, 0) / 1.5, 1)).convert("RGB")
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0)
    print(f"Saved {out}: {len(frames)} frames")


if __name__ == "__main__":
    if len(sys.argv) != 1 and (len(sys.argv) != 3 or sys.argv[1] != "--gif"):
        sys.exit(__doc__)
    try:
        chosen = Assembly(choose_photo())
    except OSError:
        sys.exit("That file could not be opened as a picture. Try a JPG or PNG.")
    if len(sys.argv) == 3:
        save_gif(chosen, sys.argv[2])
    else:
        show(chosen)
