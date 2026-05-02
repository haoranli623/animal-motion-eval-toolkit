# Examples

## Prompt TSV

`prompts.tsv` is UTF-8 text with no header:

```text
id<TAB>prompt
```

## GLB Inputs

Supported batch render layouts:

```text
input_root/
  prompt_0001/
    pred_mesh.glb
  prompt_0002/
    pred_mesh.glb
```

```text
input_root/
  prompt_0001.glb
  prompt_0002.glb
```

## Rendered Videos

Both layouts are supported by `--layout auto`:

```text
video_root/
  prompt_0001/
    rf_model/
      prompt_0001.mp4
```

```text
video_root/
  prompt_0001.mp4
```

## Multimodality

Each prompt folder must contain multiple samples from the same model and same prompt:

```text
grouped_videos/
  prompt_0001/
    seed_000.mp4
    seed_001.mp4
```
