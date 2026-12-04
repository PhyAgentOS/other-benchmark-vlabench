# Third-Party Notices

This repository and its accompanying Skill template integrate or reference the
following third-party open-source projects, datasets, and pretrained models.
External assets and checkpoints are downloaded separately at runtime and are
not bundled into this source repository or Node release archives.

## Upstream Code & Runtime Dependencies

1. **VLABench** (`OpenMOSS/VLABench`)
   - Repository: https://github.com/OpenMOSS/VLABench
   - Pinned revision: `cf588fe60c0c7282174fe979f5913170cfe69017`
   - License: MIT License (`LICENSE.txt` upstream, Copyright (c) 2024 simpler-env / OpenMOSS VLABench authors)

2. **rrt-algorithms** (`motion-planning/rrt-algorithms`)
   - Repository: https://github.com/motion-planning/rrt-algorithms
   - Pinned revision: `14e47963780affe3ff3bb9fc33a4b14e1a733e85`
   - License: MIT License

3. **PhyAgentOS `benchmark-libero` Shared Core (`_core/`, `bench_tool/`, `result.py`)**
   - Source baseline: `kirinLyu/benchmark-libero` (`feature/libero-suite-param`, commit `f1ce12d9d1b09dc126d27844dd1131939729d827`)
   - License: Apache-2.0
   - Modifications in `_core/runner.py`:
     - Added optional post-reset instruction hook (`INSTRUCTION_AFTER_RESET` / `current_instruction()`) so seed-driven VLABench episodes emit live post-reset instructions before the first observation.
     - Prefixed recorded episode video filenames with `{suite}_` to prevent multi-suite collisions within a shared `record_dir`.

4. **MuJoCo & dm_control**
   - `mujoco==3.2.2`, `dm-control==1.0.22`
   - License: Apache-2.0

5. **Open3D** (`open3d==0.19.0`)
   - License: MIT License

6. **Dora-RS / PhyAgentOS Forge 1.x** (`dora-rs==0.4.1`, `forge-msgs==1.2.0`, `forge-tool==1.0.0`)
   - License: Apache-2.0

## External Assets & Pretrained Models (Downloaded at Runtime Only)

1. **VLABench Simulation Assets (`lerobot/vlabench-assets`)**
   - Source: https://huggingface.co/datasets/lerobot/vlabench-assets
   - Pinned revision: `08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4`
   - Contents: External MuJoCo mesh and scene assets (`obj/` and `scenes/`, ~12.02 GB)

2. **SmolVLA VLABench Checkpoint (`lerobot/smolvla_vlabench`)**
   - Source: https://huggingface.co/lerobot/smolvla_vlabench
   - Pinned revision: `7ef370813eb35823caa94088b50f5389a51e4c47`
   - License: Apache-2.0 (see model card on Hugging Face)

3. **SmolVLM2-500M-Video-Instruct (`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`)**
   - Source: https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct
   - Pinned revision: `7b375e1b73b11138ff12fe22c8f2822d8fe03467`
   - License: Apache-2.0 (see model card on Hugging Face)
