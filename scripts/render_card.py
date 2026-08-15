"""Render the flock to a 16:9 mp4.

Boids are coloured by heading, so the order parameter is visible rather than
asserted: a disordered flock is a rainbow, and an aligned one collapses to a
single hue. The arena is 160 x 90 for the same reason -- it is already 16:9,
so the video needs no cropping and nothing is cut off at the edges.

    python scripts/render_card.py --out media/flocking.mp4

Frames are written as PNGs and encoded with the ffmpeg that ships inside
imageio-ffmpeg, so there is no system ffmpeg to install.
"""
import argparse
import os
import shutil
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from swarm import Flock, SwarmConfig, default_obstacles, metrics   # noqa: E402

# Light palette, matching the rest of the site's figures.
BG = "#f4f6f8"
PANEL = "#ffffff"
INK = "#1b2733"
MUTED = "#7b8794"
OBSTACLE = "#cfd8e0"
OBSTACLE_EDGE = "#94a3b1"
ACCENT = "#0f766e"

TRAIL = 14          # frames of tail behind each boid


BOID_LENGTH = 4.5   # arena units, so the quiver scale is not a magic number
SATURATION = 0.62   # full-saturation hsv is neon and unreadable at card size
VALUE = 0.80


def heading_colours(velocity, alpha=1.0):
    """Map heading angle onto hue, so alignment reads as colour agreement.

    Hue is used rather than a single accent colour because it makes the order
    parameter visible: a disordered flock is a rainbow and an aligned one is
    one colour, which is exactly what Phi measures.
    """
    angle = np.arctan2(velocity[:, 1], velocity[:, 0])
    hue = (angle + np.pi) / (2 * np.pi)
    hsv = np.column_stack([hue, np.full_like(hue, SATURATION),
                           np.full_like(hue, VALUE)])
    rgb = matplotlib.colors.hsv_to_rgb(hsv)
    return np.column_stack([rgb, np.full(len(rgb), alpha)])


def render(args):
    cfg = SwarmConfig(seed=args.seed, n_agents=args.agents)
    obstacles = None if args.no_obstacles else default_obstacles(cfg.arena)
    flock = Flock(cfg, obstacles=obstacles)

    steps = args.frames * args.stride
    result = flock.run(steps, record_every=args.stride, trace=True)
    positions, velocities = result["position"], result["velocity"]
    pol, mil = result["polarization"], result["milling"]
    n_frames = len(positions)
    print("simulated %d steps -> %d frames  (polarization %.3f -> %.3f)"
          % (steps, n_frames, pol[0], pol[-1]))

    w, h = cfg.arena
    fig = plt.figure(figsize=(args.width / 100.0, args.width * 9 / 16 / 100.0),
                     dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.set_facecolor(PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    if obstacles is not None:
        for cx, cy, r in obstacles:
            ax.add_patch(plt.Circle((cx, cy), r, facecolor=OBSTACLE,
                                    edgecolor=OBSTACLE_EDGE, lw=1.2, zorder=2))

    trails = LineCollection([], linewidths=1.4, zorder=3)
    ax.add_collection(trails)

    quiv = ax.quiver(positions[0][:, 0], positions[0][:, 1],
                     velocities[0][:, 0], velocities[0][:, 1],
                     color=heading_colours(velocities[0]),
                     angles="xy", scale_units="xy",
                     scale=cfg.cruise_speed / BOID_LENGTH,
                     width=0.0032, headwidth=3.6, headlength=4.5,
                     headaxislength=3.8, zorder=4)

    label = ax.text(0.018, 0.955, "", transform=ax.transAxes, ha="left",
                    va="top", color=INK, fontsize=11,
                    family="DejaVu Sans Mono", zorder=6)
    sub = ax.text(0.018, 0.055, "", transform=ax.transAxes, ha="left",
                  va="bottom", color=MUTED, fontsize=8.5,
                  family="DejaVu Sans Mono", zorder=6)

    # Inset trace of polarization over the whole run, with a moving marker.
    inset = fig.add_axes([0.745, 0.085, 0.225, 0.175])
    inset.set_facecolor(PANEL)
    # Boids fly across the whole arena, so the inset needs to sit above them
    # and be opaque, otherwise arrows read straight through the trace.
    inset.set_zorder(10)
    inset.patch.set_alpha(1.0)
    inset.set_xlim(0, n_frames - 1)
    inset.set_ylim(0, 1.0)
    inset.set_xticks([])
    inset.set_yticks([0, 1])
    inset.tick_params(labelsize=7, colors=MUTED, length=2)
    for side in ("top", "right"):
        inset.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        inset.spines[side].set_color(MUTED)
        inset.spines[side].set_linewidth(0.6)
    baseline = metrics.expected_random_polarization(cfg.n_agents)
    inset.axhline(baseline, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    inset.plot(pol, color=ACCENT, lw=1.3)
    marker, = inset.plot([0], [pol[0]], "o", color=ACCENT, ms=3.5)
    inset.set_title("polarization $\\Phi$", fontsize=7.5, color=MUTED, pad=3)

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_frames")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)

    for i in range(n_frames):
        p, v = positions[i], velocities[i]
        quiv.set_offsets(p)
        quiv.set_UVC(v[:, 0], v[:, 1])
        quiv.set_color(heading_colours(v))

        start = max(0, i - TRAIL)
        if i > start:
            seg = positions[start:i + 1].transpose(1, 0, 2)
            # A boid that wrapped nothing still jumps if it was ejected by a
            # contact; long segments are dropped so no streak crosses the
            # arena.
            trails.set_segments(list(seg))
            trails.set_color(heading_colours(v, alpha=0.38))

        label.set_text("$\\Phi$ %.2f    M %.2f" % (pol[i], mil[i]))
        sub.set_text("%d boids  .  separation / alignment / cohesion  .  "
                     "colour = heading" % cfg.n_agents)
        marker.set_data([i], [pol[i]])

        fig.savefig(os.path.join(out_dir, "f%05d.png" % i), facecolor=BG)
        if i % 60 == 0:
            print("  frame %3d/%d  phi %.3f" % (i, n_frames, pol[i]))

    plt.close(fig)
    encode(out_dir, args.out, args.fps, args.crf)
    if not args.keep_frames:
        shutil.rmtree(out_dir)


def encode(frame_dir, out_path, fps, crf):
    import imageio_ffmpeg

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        "-framerate", str(fps), "-i", os.path.join(frame_dir, "f%05d.png"),
        "-c:v", "libx264", "-preset", "veryslow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out_path,
    ]
    subprocess.run(cmd, check=True)
    size = os.path.getsize(out_path)
    print("wrote %s  (%.0f KB)" % (out_path, size / 1024.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="media/flocking.mp4")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--agents", type=int, default=50)
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--stride", type=int, default=2,
                    help="simulation steps per rendered frame")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--crf", type=int, default=26)
    ap.add_argument("--no-obstacles", action="store_true")
    ap.add_argument("--keep-frames", action="store_true")
    render(ap.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
