#!/usr/bin/env python3
"""An animation of one test run in the changing mix, as docs/figures/run.gif.

    PYTHONPATH=. python scripts/animate.py
"""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import ROOT  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from markerloc.conditions import record_condition, schedule, true_camera  # noqa: E402
from markerloc.geometry import Camera  # noqa: E402
from markerloc.noise import load_models  # noqa: E402
from markerloc.simulate import camera_image, make_world, run_filter  # noqa: E402

SEED = 20000  # the first test run, not picked by its result
DURATION = 60.0
EVERY = 8  # odometry steps per frame: every second image
ZOOM = 6.0  # half width of the close view, cm
NAMES = {
    "same": "as in training",
    "blur": "strong blur",
    "dark": "darkness",
    "occlusion": "occlusion",
}


def condition_name(now):
    if now.exposure > 0.03:
        return NAMES["blur"]
    if now.light < 0.3:
        return NAMES["dark"]
    return NAMES["occlusion" if now.occlusion > 0 else "same"]


def ellipse(centre, covariance, colour, scale=1.0):
    values, vectors = np.linalg.eigh(covariance * scale**2)
    width, height = 2 * np.sqrt(values * chi2.ppf(0.95, 2))
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    return Ellipse(centre, width, height, angle=angle, fill=False, color=colour, lw=1.5)


def gif_palette():
    """Greys for the images and text, and the line colours with their blends.

    A palette chosen from the frames would give the few coloured pixels to grey.
    """
    colours = [[round(255 * i / 47)] * 3 for i in range(48)]
    for code in ("9a9a9a", "f47230", "257de0", "ff8c00"):
        rgb = np.array([int(code[i : i + 2], 16) for i in (0, 2, 4)])
        for share in (0.35, 0.6, 0.8, 1.0):
            colours.append(np.round(share * rgb + (1 - share) * 255).astype(int).tolist())
    image = Image.new("P", (1, 1))
    image.putpalette([v for c in colours for v in c])
    return image


def main():
    palette = gif_palette()
    models = load_models()
    recording = record_condition("mix", SEED, DURATION)
    world = make_world(SEED, DURATION)
    plan = schedule("mix", SEED, DURATION)
    camera = true_camera("mix", Camera())
    estimates = {
        "odometry only": (run_filter(recording), "#9a9a9a"),
        "fixed noise": (run_filter(recording, models["fixed"]), "#f47230"),
        "learned noise": (run_filter(recording, models["learned"][0]), "#257de0"),
    }
    truth = recording.poses
    room = recording.room

    frames = []
    for step in range(EVERY, len(recording.readings) + 1, EVERY):
        figure = plt.figure(figsize=(9.0, 3.3), dpi=95)
        view = figure.add_axes((0.005, 0.12, 0.36, 0.76))
        top = figure.add_axes((0.375, 0.12, 0.31, 0.76))
        close = figure.add_axes((0.735, 0.12, 0.25, 0.76))

        now = plan(step)
        picture = camera_image(world, step, now, camera)
        colour = cv2.cvtColor(picture, cv2.COLOR_GRAY2RGB)
        for d in recording.frames[step]:
            cv2.polylines(colour, [np.int32(np.round(d.corners))], True, (255, 140, 0), 2)
        view.imshow(cv2.resize(colour, (320, 240), interpolation=cv2.INTER_AREA))
        view.set_title(f"camera: {condition_name(now)}", fontsize=10)
        view.axis("off")

        top.add_patch(Rectangle((0, 0), room.width, room.depth, fill=False))
        top.scatter(
            [m.x for m in room.markers],
            [m.y for m in room.markers],
            marker="s",
            color="black",
            s=10,
            clip_on=False,
        )
        top.plot(*truth[: step + 1, :2].T, color="black", lw=1, label="true")
        for label, ((poses, _), line) in estimates.items():
            top.plot(*poses[: step + 1, :2].T, color=line, lw=1.4, label=label)
        top.plot(*truth[step, :2], "o", color="black", ms=5)
        top.set_xlim(-0.6, room.width + 0.6)
        top.set_ylim(-0.6, room.depth + 0.6)
        top.set_aspect("equal")
        top.axis("off")
        top.set_title(f"room, time {step * 0.05:4.1f} s", fontsize=10)

        close.plot(0, 0, "+", color="black", ms=10, mew=1.5)
        for label in ("fixed noise", "learned noise"):
            (poses, covariances), line = estimates[label]
            offset = 100 * (poses[step, :2] - truth[step, :2])
            close.plot(*offset, "o", color=line, ms=5, label=label)
            close.add_patch(ellipse(offset, covariances[step, :2, :2], line, 100.0))
        close.set_xlim(-ZOOM, ZOOM)
        close.set_ylim(-ZOOM, ZOOM)
        close.set_aspect("equal")
        close.tick_params(labelsize=7)
        close.set_title("error (cm) and 95 % ellipses", fontsize=10)

        handles, labels = top.get_legend_handles_labels()
        figure.legend(
            handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8
        )
        figure.canvas.draw()
        image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
        frames.append(image.quantize(palette=palette, dither=Image.Dither.NONE))
        plt.close(figure)

    path = ROOT / "docs" / "figures" / "run.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=120,
        loop=0,
        optimize=True,
    )
    print(f"{path}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
