# Pixel art: stars that build your picture

Choose a picture. Little black and white stars fly in and build it, then a slow splash of color brings it to life. The stars speed up and slow down with the music.

## How to use it

You need Windows and Python 3.9 or newer.

**1. Download it.** Click the green **Code** button on this page, choose **Download ZIP**, then unzip it.

**2. Open a terminal in the folder.** Right-click an empty space in the folder and choose **Open in Terminal**.

**3. Set it up (first time only).**

```powershell
python -m venv .venv
.venv\Scripts\pip install numpy pillow
```

**4. Run it.**

```powershell
.venv\Scripts\python pixel_art.py
```

**5. Choose your picture.** A window opens and asks for one. Any shape works, and the picture never leaves your computer.

| To | Do this |
|---|---|
| Play it again, once the picture is in color | Press Space or click the picture |
| Turn the sound on or off | Press S |
| Close it | Press Esc |

To always use the same picture, save it in the folder as `photo.png` and the tool stops asking.

## Save it as a GIF

```powershell
.venv\Scripts\python pixel_art.py --gif my_art.gif
```

GIFs have no sound, so in the GIF the stars fly at a steady speed.

## Music

`tune.wav` is a short clip of *Hamari Adhuri Kahani*, sung by Arijit Singh, music by Jeet Gannguli. The rights belong to its owners. Without this file the tool plays silently.
