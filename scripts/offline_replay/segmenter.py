"""Inference backends for recorded frames."""

from contextlib import nullcontext

import numpy as np

from smartcane.vision.segmentation_common import MODEL_SIZE, preprocess
from smartcane.vision.segmentation_cpu import CpuSegmenter
from smartcane.vision.segmentation_npu import NpuSegmenter


class CudaSegmenter:
    def __init__(self, model, threads):
        import onnxruntime as ort

        provider = "CUDAExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError("Install ONNX Runtime with its CUDA provider")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(msvc=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model), sess_options=options, providers=[provider]
        )
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(
                "CUDA could not start. Check the CUDA and cuDNN runtimes"
            )
        self.session.disable_fallback()
        (input_node,) = self.session.get_inputs()
        if input_node.shape != [1, 3, *MODEL_SIZE[::-1]]:
            raise ValueError("Expected a PP-LiteSeg model with input shape 1x3x352x640")
        self.input_name = input_node.name

    def predict(self, frame):
        resized, tensor = preprocess(frame)
        (logits,) = self.session.run(None, {self.input_name: tensor})
        if logits.shape != (1, 3, *MODEL_SIZE[::-1]):
            raise ValueError("Expected three PP-LiteSeg output channels at 640x352")
        return resized, logits[0].argmax(axis=0).astype(np.uint8)


def open_segmenter(model, backend, threads, library):
    if backend == "npu":
        return NpuSegmenter(model, library)
    runner = CudaSegmenter if backend == "cuda" else CpuSegmenter
    return nullcontext(runner(model, threads))
