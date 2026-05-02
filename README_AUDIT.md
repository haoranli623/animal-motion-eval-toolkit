# Toolkit Audit

Date: 2026-05-02

## Checklist

| Check | Status | Notes |
|---|---:|---|
| README explains each tool | PASS | Render, CLIPSim, Diversity, and Multimodality are covered. |
| README includes quick-start commands | PASS | Four direct commands are present. |
| README explains prompt requirements | PASS | Includes a "Which Tool Needs Prompts?" table. |
| README explains input layouts | PASS | Prompt TSV, rendered videos, GLB batch layouts, and multimodality layouts are documented. |
| README explains dependencies | PASS | Python requirements, Blender, ffmpeg, CLIP import, and local checkpoint path are documented. |
| README explains output files | PASS | Added metric output file section. |
| README explains limitations | PASS | CLIPSim, Diversity, and Multimodality caveats are documented. |
| README explains parallel usage | PASS | Added simple independent-process guidance. |
| CLI help commands | PASS | All scripts print help with `python3`. |
| Import robustness | PASS | `from metrics import common` works. |
| Unit-style checks | PASS | Prompt parsing, key inference, cosine distance, and fake pairwise multimodality math passed. |
| Forbidden local path scan | PASS | No forbidden local path strings found outside ignored cache/git dirs. |
| Media/checkpoint scan | PASS | No committed video, GLB/FBX/OBJ, or checkpoint files found. |
| Git status | PASS | Only source, docs, examples, and config files are untracked. |

## Commands Tested

`python` is not available on this machine, so help and unit checks were validated with `python3`.

```bash
python3 render_glb/batch_render_glb.py --help
python3 render_glb/render_one_glb.py --help
python3 metrics/clipsim.py --help
python3 metrics/diversity.py --help
python3 metrics/multimodality.py --help
python3 metrics/make_random_groups.py --help
python3 -c "from metrics import common; print('common import ok')"
```

Unit-style checks:

```bash
python3 -c "from pathlib import Path; from metrics.common import read_prompts_tsv; p=read_prompts_tsv(Path('examples/prompts.tsv')); assert len(p)==3"
python3 -c "from pathlib import Path; from metrics.common import infer_key; assert infer_key(Path('video_root/id/rf_model/id.mp4'),'rf_model')=='id'; assert infer_key(Path('video_root/id.mp4'),'flat')=='id'"
python3 -c "from metrics.common import cosine_distance; assert abs(cosine_distance([1,0],[0,1])-1.0)<1e-9"
python3 -c "from metrics.common import cosine_distance; vecs=[[1,0],[0,1],[1,0]]; ds=[cosine_distance(vecs[i],vecs[j]) for i in range(3) for j in range(i+1,3)]; assert abs(sum(ds)/len(ds)-(2/3))<1e-9"
```

Repository hygiene checks:

```bash
grep -R "<forbidden local path patterns>" -n . --exclude-dir=.git --exclude-dir=__pycache__ || true
find . \( -name "*.mp4" -o -name "*.glb" -o -name "*.fbx" -o -name "*.obj" -o -name "*.pt" -o -name "*.pth" -o -name "*.ckpt" -o -name "*.safetensors" \) -print
git -c safe.directory=<repo> status --short
```

## Fixes Made

- Updated `README.md` with metric output files and parallel usage guidance.
- Delayed optional/heavy imports in metric/render scripts so `--help` and `from metrics import common` work even before optional dependencies are installed.
- Kept the repo structure simple; no package scaffolding was added beyond the existing `metrics/common.py`.

No render jobs, metric jobs, package installs, data copies, or external project modifications were performed.

## Teammate Usage Summary

1. Render GLBs with `render_glb/batch_render_glb.py`.
2. Run CLIPSim with `metrics/clipsim.py` and a prompt TSV.
3. Run video-only Diversity with `metrics/diversity.py`.
4. Run prompt-conditioned Multimodality with `metrics/multimodality.py` only when videos are grouped by same prompt and different seeds.

The repo is ready to stage and commit locally.
