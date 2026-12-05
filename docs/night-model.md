# Night model for the A733 NPU

> The ONNX model is in `models/cane_ppliteseg_640x352_night.onnx`. The quantization and
> comparison images are not kept in git, like the calibration photos: download
> `night_model_for_npu.zip` from the team's shared drive (link: TODO) and use its
> `quant-images/` and `compare-images-night2/` folders.
>
> ONNX 模型在 `models/cane_ppliteseg_640x352_night.onnx`。量化和对比用的图片不放进 git（跟标定照片一样），
> 从组里的共享网盘下载 `night_model_for_npu.zip`（链接：TODO），使用里面的 `quant-images/` 和 `compare-images-night2/`。

PP-LiteSeg STDC1, 3 classes (walkable / road / obstacle), retrained on 29 Nov with
night frames from the outdoor_003 walk. Same input and output as the current day model,
so the steps in `docs/npu-wsl.md` apply unchanged.

| | Day model (on the cane now) | This night model |
|---|---|---|
| Day mIoU (walk1) | 0.912 | **0.935** |
| Night mIoU (night2) | 0.639 | **0.831** |
| Night: road called walkable | 22.3% | **10.7%** |

Scores are from the float model on a laptop; check again after INT8 conversion.

## Files

```text
night_model_for_npu/
|-- models/cane_ppliteseg_640x352_night.onnx   input 1x3x352x640, opset 13
|-- quant-images/          200 raw camera frames for quantization
|                          100 day (walk2_*) + 100 night (night1_*), 1280x720
`-- compare-images-night2/ 110 night frames NOT used for training or quantization
```

ONNX SHA-256: `188b9bbfd7c660e18d1f6b2f539cfe430782f6d10106ebb3fe75e5991c796fd0`

## How to convert

Follow `docs/npu-wsl.md` in the team repo, with two changes:

1. Put `models/cane_ppliteseg_640x352_night.onnx` in the WSL `models/` folder and set
   `model=cane_ppliteseg_640x352_night` (or rename the file to
   `cane_ppliteseg_640x352.onnx`).
2. Use **all 200 images in `quant-images/`** for `npu-work/quant-images/`.
   Keep both day and night frames: quantizing on day frames only may lose most of the
   night improvement.

After conversion, compare CPU and NPU on `compare-images-night2/` (do not add these to
the quantization set). Then copy the `.nb` to `models/` on the Cubie and pass it with
`--model`; the VIPLite library and the run scripts do not change.

---

## 中文说明

这是 11 月 29 日加入夜间画面重新训练的模型。输入输出格式和现在板子上的白天模型完全一样，所以按 repo 里 `docs/npu-wsl.md` 的步骤转换即可，只改两处：

1. 模型文件名用 `cane_ppliteseg_640x352_night.onnx`，把命令里的 `model=` 改成 `cane_ppliteseg_640x352_night`，或者直接把文件改名成 `cane_ppliteseg_640x352.onnx`。
2. 量化图片用 `quant-images/` 里的**全部 200 张**（100 张白天 + 100 张夜间）。**一定要包含夜间图**，只用白天图量化的话，夜间的提升可能会丢掉大半。

转换完后，用 `compare-images-night2/` 里的 110 张对比 CPU 和 NPU 的结果，看 INT8 损失了多少（这些图不要放进量化图里）。最后把 `.nb` 放到板子的 `models/` 里，用 `--model` 指定就行，其他都不用改。
