# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import inspect
import unittest
from types import SimpleNamespace

import torch

from model_eval.run_inference import ArtiFixerCorrector, parse_args
from model_training.pipeline.kv_cache_pipeline import ArtifixerKvCachePipeline


def stub_pipeline():
    """A KV-cache pipeline with no models: encoders return fixed tensors and the sampler records its bound args."""
    pipe = object.__new__(ArtifixerKvCachePipeline)
    pipe.vae = SimpleNamespace(device=torch.device("cpu"))
    pipe.encode_video_frames = lambda frames: torch.zeros(frames.shape[0], 16, 2, 4, 4)
    pipe.encode_neighbors = lambda neighbors, max_per_encode: torch.zeros(neighbors.shape[0], 16, 2, 4, 4)
    calls = []
    signature = inspect.signature(ArtifixerKvCachePipeline.generate_samples_from_batch)

    def generate_samples_from_batch(*args, **kwargs):
        bound = signature.bind(pipe, *args, **kwargs)
        bound.apply_defaults()
        calls.append(bound.arguments)
        return torch.zeros(1)

    pipe.generate_samples_from_batch = generate_samples_from_batch
    return pipe, calls


def denoise(pipe, **kwargs):
    return pipe.denoise_to_latents(
        rendered_rgb=torch.zeros(1, 3, 5, 32, 32),
        rendered_opacity=torch.ones(1, 5, 32, 32),
        neighbors=torch.zeros(1, 3, 2, 32, 32),
        camera_rays=torch.zeros(1),
        w2cs=torch.zeros(1),
        neighbor_w2cs=torch.zeros(1),
        Ks=torch.zeros(1),
        neighbor_Ks=torch.zeros(1),
        prompt=torch.zeros(1, 4, 8),
        num_inference_steps=4,
        **kwargs,
    )


class KvCacheIgnoreNeighborsTests(unittest.TestCase):
    def test_show_progress_does_not_drop_neighbors(self) -> None:
        pipe, calls = stub_pipeline()
        denoise(pipe, show_progress=True, progress_bar_leave=False)
        (call,) = calls
        self.assertFalse(call["ignore_neighbors"])
        self.assertFalse(call["use_exit_flag"])
        self.assertTrue(call["show_progress"])
        self.assertFalse(call["progress_bar_leave"])

    def test_ignore_neighbors_is_forwarded(self) -> None:
        pipe, calls = stub_pipeline()
        denoise(pipe, ignore_neighbors=True)
        self.assertTrue(calls[0]["ignore_neighbors"])
        self.assertFalse(calls[0]["show_progress"])

    def test_cli_default_keeps_neighbors(self) -> None:
        base = ["--evalset", "reconstructed_colmap", "--checkpoint_pt", "x.pt", "--save_dir", ".",
                "--split_path", "s.json", "--render_trajectory", "trajectory"]
        self.assertFalse(parse_args(base).ignore_neighbors)
        self.assertTrue(parse_args([*base, "--ignore_neighbors"]).ignore_neighbors)


    def test_corrector_requires_an_explicit_ignore_neighbors(self) -> None:
        class Probe(ArtiFixerCorrector):
            def __init__(self, args, *, fp8_ckpt=None):
                self.args = args

        with self.assertRaises(TypeError):
            Probe.for_reconstructed_colmap("x.pt")
        self.assertTrue(Probe.for_reconstructed_colmap("x.pt", ignore_neighbors=True).args.ignore_neighbors)
        self.assertFalse(Probe.for_reconstructed_colmap("x.pt", ignore_neighbors=False).args.ignore_neighbors)


if __name__ == "__main__":
    unittest.main()
