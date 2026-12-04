#!/usr/bin/env python3
"""Convert OpenPI Orbax VLABench Pi0.5 checkpoint to native LeRobot 0.7 Pi0.5 format.

Supports `VLABench/pi05-primitive-10task` (and other `Shiduo-zh/openpi` VLABench Pi0.5
Orbax checkpoints). Bypasses `PI0Pytorch` instantiation (no `transformers_replace` patch
required) by invoking OpenPI's exact parameter slicers and writing LeRobot 0.7's `model.*`
safetensors layout, `config.json`, `policy_preprocessor.json` (`QUANTILES` +
`relative_actions_processor` + `Pi0NewLineProcessor` for `discrete_state_input=False`),
`policy_postprocessor.json` (`QUANTILES` + `absolute_actions_processor`), and local
PaliGemma tokenizer files.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

IMAGE_RESOLUTION = [224, 224]
# Exact OpenPI VLABenchInputs camera order:
#   base_0_rgb        = observation/image        (VLABench rgb[2] = front)
#   left_wrist_0_rgb  = observation/second_image (VLABench rgb[0] = right)
#   right_wrist_0_rgb = observation/wrist_image  (VLABench rgb[3] = wrist)
CAMERA_ALIASES = ("image", "second_image", "wrist_image")
ACTION_NAMES = [
    "eef_pos_x",
    "eef_pos_y",
    "eef_pos_z",
    "eef_euler_x",
    "eef_euler_y",
    "eef_euler_z",
    "gripper",
]
TOKENIZER_NAME = "google/paligemma-3b-pt-224"
TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "special_tokens_map.json",
)


def convert_orbax_to_lerobot_tensors(
    orbax_dir: Path, openpi_root: Path, precision: str
) -> dict[str, torch.Tensor]:
    src_dir = str((openpi_root / "src").resolve())
    examples_dir = str((openpi_root / "examples").resolve())
    for p in (src_dir, examples_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import convert_jax_model_to_pytorch as conv  # type: ignore
    import openpi.models.gemma as openpi_gemma  # type: ignore

    print(f"[convert_vlabench_pi05] restoring Orbax params from {orbax_dir}...", flush=True)
    initial_params = conv.slice_initial_orbax_checkpoint(
        checkpoint_dir=str(orbax_dir), restore_precision="float32"
    )

    proj_keys = ["action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out"]
    projection_params: dict[str, torch.Tensor] = {}
    for key in proj_keys:
        k_p = initial_params["projection_params"][key]["kernel"]
        b_p = initial_params["projection_params"][key]["bias"]
        weight = k_p["value"] if isinstance(k_p, dict) else k_p
        bias = b_p["value"] if isinstance(b_p, dict) else b_p
        projection_params[f"{key}.weight"] = torch.from_numpy(np.array(weight)).T
        projection_params[f"{key}.bias"] = torch.from_numpy(np.array(bias))

    class PaliGemmaConfig:
        def __init__(self) -> None:
            self.vision_config = type(
                "obj",
                (object,),
                {
                    "hidden_size": 1152,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "intermediate_size": 4304,
                    "patch_size": 14,
                    "projection_dim": 2048,
                },
            )()
            self.text_config = type(
                "obj",
                (object,),
                {
                    "hidden_size": 2048,
                    "num_hidden_layers": 18,
                    "num_attention_heads": 8,
                    "head_dim": 256,
                    "intermediate_size": 16384,
                },
            )()

    paligemma_params, expert_params = conv.slice_paligemma_state_dict(
        initial_params["paligemma_params"], PaliGemmaConfig()
    )
    action_expert_config = openpi_gemma.get_config("gemma_300m")
    gemma_params = conv.slice_gemma_state_dict(
        expert_params,
        action_expert_config,
        num_expert=1,
        checkpoint_dir=str(orbax_dir),
        pi05=True,
    )

    all_params: dict[str, torch.Tensor] = {
        **paligemma_params,
        **gemma_params,
        **projection_params,
    }

    emb_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
    lm_key = "paligemma_with_expert.paligemma.lm_head.weight"
    if emb_key in all_params and lm_key not in all_params:
        all_params[lm_key] = all_params[emb_key].clone()
    elif lm_key in all_params and emb_key not in all_params:
        all_params[emb_key] = all_params[lm_key].clone()

    target_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    out: dict[str, torch.Tensor] = {
        "model." + k: v.to(dtype=target_dtype).contiguous() for k, v in all_params.items()
    }
    expert_lm_key = "model.paligemma_with_expert.gemma_expert.lm_head.weight"
    if expert_lm_key not in out:
        out[expert_lm_key] = torch.zeros((257152, 1024), dtype=target_dtype)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--orbax-dir", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--openpi-root", type=Path, required=True)
    ap.add_argument("--precision", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--action-horizon", type=int, default=10)
    ap.add_argument("--n-action-steps", type=int, default=5)
    ap.add_argument("--discrete-state-input", action="store_true", default=False)
    args = ap.parse_args()

    norm_path = next(args.orbax_dir.rglob("norm_stats.json"), None)
    if norm_path is None:
        raise FileNotFoundError(f"norm_stats.json not found under {args.orbax_dir}")
    norm_stats = json.loads(norm_path.read_text(encoding="utf-8"))["norm_stats"]

    args.dst.mkdir(parents=True, exist_ok=True)
    weights = convert_orbax_to_lerobot_tensors(args.orbax_dir, args.openpi_root, args.precision)
    save_file(weights, str(args.dst / "model.safetensors"), metadata={"format": "pt"})

    input_features = {
        f"observation.images.{alias}": {"type": "VISUAL", "shape": [3, 480, 480]}
        for alias in CAMERA_ALIASES
    }
    input_features["observation.state"] = {"type": "STATE", "shape": [7]}

    config = {
        "type": "pi05",
        "n_obs_steps": 1,
        "input_features": input_features,
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        "device": "cuda",
        "use_amp": False,
        "use_peft": False,
        "push_to_hub": False,
        "repo_id": None,
        "private": None,
        "tags": None,
        "license": None,
        "pretrained_path": "lerobot/pi05_base",
        "pretrained_revision": None,
        "paligemma_variant": "gemma_2b",
        "action_expert_variant": "gemma_300m",
        "dtype": args.precision,
        "chunk_size": args.action_horizon,
        "n_action_steps": args.n_action_steps,
        "max_state_dim": 32,
        "max_action_dim": 32,
        "num_inference_steps": 10,
        "time_sampling_beta_alpha": 1.5,
        "time_sampling_beta_beta": 1.0,
        "time_sampling_scale": 0.999,
        "time_sampling_offset": 0.001,
        "min_period": 0.004,
        "max_period": 4.0,
        "use_relative_actions": True,
        "relative_exclude_joints": ["gripper"],
        "action_feature_names": ACTION_NAMES,
        "rtc_config": None,
        "image_resolution": IMAGE_RESOLUTION,
        "empty_cameras": 0,
        "tokenizer_max_length": 200,
        "normalization_mapping": {
            "VISUAL": "IDENTITY",
            "STATE": "QUANTILES",
            "ACTION": "QUANTILES",
        },
        "gradient_checkpointing": False,
        "compile_model": False,
        "compile_mode": "default",
        "freeze_vision_encoder": False,
        "train_expert_only": False,
    }
    (args.dst / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def t(vals, dtype=torch.float32):
        return torch.tensor(vals, dtype=dtype)

    pre_stats = {}
    for feat, block in (("observation.state", norm_stats["state"]), ("action", norm_stats["actions"])):
        pre_stats[f"{feat}.mean"] = t(block["mean"][:7])
        pre_stats[f"{feat}.std"] = t(block["std"][:7])
        pre_stats[f"{feat}.q01"] = t(block["q01"][:7])
        pre_stats[f"{feat}.q99"] = t(block["q99"][:7])
        pre_stats[f"{feat}.min"] = t(block["q01"][:7])
        pre_stats[f"{feat}.max"] = t(block["q99"][:7])
        pre_stats[f"{feat}.count"] = t([1], dtype=torch.int64)
    for alias in CAMERA_ALIASES:
        feat = f"observation.images.{alias}"
        pre_stats[f"{feat}.mean"] = torch.zeros(3, 1, 1)
        pre_stats[f"{feat}.std"] = torch.ones(3, 1, 1)
        pre_stats[f"{feat}.min"] = torch.zeros(3, 1, 1)
        pre_stats[f"{feat}.max"] = torch.ones(3, 1, 1)
        pre_stats[f"{feat}.count"] = torch.ones(1, 1, 1, dtype=torch.int64)

    post_stats = {k: v for k, v in pre_stats.items() if k.startswith("action.")}
    save_file(pre_stats, str(args.dst / "policy_preprocessor_step_3_normalizer_processor.safetensors"))
    save_file(post_stats, str(args.dst / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))

    features_all = dict(input_features)
    features_all["action"] = config["output_features"]["action"]
    prompt_step = (
        {
            "registry_name": "pi05_prepare_state_tokenizer_processor_step",
            "config": {"max_state_dim": 32, "task_key": "task", "include_state_in_prompt": True},
        }
        if args.discrete_state_input
        else {
            "class": "lerobot.policies.pi0.processor_pi0.Pi0NewLineProcessor",
            "config": {},
        }
    )

    preprocessor = {
        "name": "policy_preprocessor",
        "steps": [
            {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
            {"registry_name": "to_batch_processor", "config": {}},
            {
                "registry_name": "relative_actions_processor",
                "config": {
                    "enabled": True,
                    "exclude_joints": ["gripper"],
                    "action_names": ACTION_NAMES,
                },
            },
            {
                "registry_name": "normalizer_processor",
                "config": {
                    "eps": 1e-08,
                    "features": features_all,
                    "norm_map": config["normalization_mapping"],
                },
                "state_file": "policy_preprocessor_step_3_normalizer_processor.safetensors",
            },
            prompt_step,
            {
                "registry_name": "tokenizer_processor",
                "config": {
                    "max_length": config["tokenizer_max_length"],
                    "task_key": "task",
                    "padding_side": "right",
                    "padding": "max_length",
                    "truncation": True,
                    "tokenizer_name": TOKENIZER_NAME,
                },
            },
            {"registry_name": "device_processor", "config": {"device": "cuda", "float_dtype": None}},
        ],
    }
    postprocessor = {
        "name": "policy_postprocessor",
        "steps": [
            {
                "registry_name": "unnormalizer_processor",
                "config": {
                    "eps": 1e-08,
                    "features": {"action": config["output_features"]["action"]},
                    "norm_map": config["normalization_mapping"],
                },
                "state_file": "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
            },
            {"registry_name": "absolute_actions_processor", "config": {"enabled": True}},
            {"registry_name": "device_processor", "config": {"device": "cpu", "float_dtype": None}},
        ],
    }
    (args.dst / "policy_preprocessor.json").write_text(json.dumps(preprocessor, indent=2) + "\n", encoding="utf-8")
    (args.dst / "policy_postprocessor.json").write_text(json.dumps(postprocessor, indent=2) + "\n", encoding="utf-8")

    for fname in TOKENIZER_FILES:
        src_f = args.tokenizer / fname
        if src_f.is_file():
            shutil.copy2(src_f, args.dst / fname)
    if (args.dst / "tokenizer.model").is_file() and not (args.dst / "spiece.model").exists():
        shutil.copy2(args.dst / "tokenizer.model", args.dst / "spiece.model")

    print(f"[convert_vlabench_pi05] DONE ({len(weights)} tensors) -> {args.dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
