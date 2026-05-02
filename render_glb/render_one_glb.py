#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


BLENDER_SCRIPT = r'''
import argparse
import os
import sys

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb-path", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--res-x", type=int, default=960)
    parser.add_argument("--res-y", type=int, default=540)
    parser.add_argument("--max-frames", type=int, default=16)
    return parser.parse_args(argv)


def reset_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablock in (bpy.data.meshes, bpy.data.lights, bpy.data.cameras, bpy.data.armatures, bpy.data.materials):
        for item in list(datablock):
            if item.users == 0:
                datablock.remove(item)


def bbox(mesh_objects):
    corners = []
    for obj in mesh_objects:
        corners.extend([obj.matrix_world @ Vector(c) for c in obj.bound_box])
    min_v = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
    max_v = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
    center = (min_v + max_v) * 0.5
    size = max_v - min_v
    return center, max(size.x, size.y, size.z)


def point_toward(obj, target):
    direction = target - obj.location
    if direction.length > 1e-8:
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_light(name, loc, target, size, energy):
    data = bpy.data.lights.new(name=name, type="AREA")
    data.size = size
    data.energy = energy
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    point_toward(obj, target)


args = parse_args()
os.makedirs(args.frames_dir, exist_ok=True)
reset_scene()
bpy.ops.import_scene.gltf(filepath=args.glb_path)
mesh_objects = [o for o in bpy.data.objects if o.type == "MESH"]
if not mesh_objects:
    raise RuntimeError("No mesh objects found in GLB")

scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.render.fps = args.fps
scene.render.resolution_x = args.res_x
scene.render.resolution_y = args.res_y
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = os.path.join(args.frames_dir, "frame_")
if args.max_frames > 0:
    scene.frame_end = min(int(scene.frame_end), int(scene.frame_start) + args.max_frames - 1)

center, max_dim = bbox(mesh_objects)
target = bpy.data.objects.new("Target", None)
bpy.context.collection.objects.link(target)
target.location = center
cam_data = bpy.data.cameras.new("Camera")
cam = bpy.data.objects.new("Camera", cam_data)
bpy.context.collection.objects.link(cam)
scene.camera = cam
dist = max(2.5, max_dim * 2.5)
cam.location = center + Vector((0.0, -dist, dist * 0.45))
con = cam.constraints.new(type="TRACK_TO")
con.target = target
con.track_axis = "TRACK_NEGATIVE_Z"
con.up_axis = "UP_Y"
add_light("Key", center + Vector((max_dim * 2.0, -max_dim * 2.0, max_dim * 2.5)), center, max(1.0, max_dim * 0.8), 1800)
add_light("Fill", center + Vector((-max_dim * 2.0, -max_dim * 1.5, max_dim * 1.2)), center, max(1.0, max_dim * 0.8), 900)
add_light("Rim", center + Vector((0.0, max_dim * 2.8, max_dim * 2.2)), center, max(1.0, max_dim * 0.8), 1200)

print(f"[render] frames {scene.frame_start}..{scene.frame_end}")
bpy.ops.render.render(animation=True)
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render one GLB to one MP4 using Blender and ffmpeg.")
    parser.add_argument("--glb-path", type=Path, required=True)
    parser.add_argument("--out-mp4", type=Path, required=True)
    parser.add_argument("--blender-bin", type=Path, required=True)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--res-x", type=int, default=960)
    parser.add_argument("--res-y", type=int, default=540)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--keep-frames", action="store_true")
    return parser.parse_args()


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("$ " + " ".join(str(x) for x in cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")


def main() -> None:
    args = parse_args()
    if not args.glb_path.exists():
        raise FileNotFoundError(args.glb_path)
    if not args.blender_bin.exists():
        raise FileNotFoundError(args.blender_bin)
    if args.out_mp4.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {args.out_mp4}")

    frames_dir = args.work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    blender_script = args.work_dir / "_render_glb_frames.py"
    blender_script.write_text(BLENDER_SCRIPT, encoding="utf-8")

    run(
        [
            str(args.blender_bin),
            "-b",
            "-P",
            str(blender_script),
            "--",
            "--glb-path",
            str(args.glb_path),
            "--frames-dir",
            str(frames_dir),
            "--fps",
            str(args.fps),
            "--res-x",
            str(args.res_x),
            "--res-y",
            str(args.res_y),
            "--max-frames",
            str(args.max_frames),
        ]
    )
    run(
        [
            args.ffmpeg_bin,
            "-y",
            "-framerate",
            str(args.fps),
            "-start_number",
            "1",
            "-i",
            str(frames_dir / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(args.out_mp4),
        ]
    )
    if not args.out_mp4.exists() or args.out_mp4.stat().st_size <= 0:
        raise RuntimeError(f"Missing or empty output MP4: {args.out_mp4}")
    if not args.keep_frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
        blender_script.unlink(missing_ok=True)
        try:
            args.work_dir.rmdir()
        except OSError:
            pass
    print(f"saved: {args.out_mp4}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
