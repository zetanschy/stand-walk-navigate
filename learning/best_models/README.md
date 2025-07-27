# Best trained models

Curated "best" policies for the two working behaviors, committed via Git LFS. Each folder
holds the deployable policy (`policy.pt` / `policy.onnx`), the final rsl_rl checkpoint
(`model_*.pt`), and the run's `params/` (env + agent config needed to reconstruct the runner).

| Folder | Behavior | Task | Source run |
|---|---|---|---|
| [`locomotion_rough/`](locomotion_rough/) | Velocity locomotion (rough terrain, wheeled-legged) | `RobotLab-Isaac-Velocity-Rough-Hybriped-v0` | `robot_lab/logs/rsl_rl/hybriped_rough/2025-09-06_11-37-51_maxSpeed1` (`model_19999`) |
| [`recovery_rough/`](recovery_rough/) | Fall recovery (rough, pose curriculum) | `Isaac-Recovery-Rough-Wheeled-Hybriped-LoadPoses-v0` | `IsaacLab/logs/rsl_rl/LoadPose_Recovery_rough/2025-10-06_21-39-02` (`model_12499`) |

## How to use

**Deployment (Isaac Sim / navigation):** the nav scripts load the jit policy directly —
point them at `policy.pt` (see `navigation/isaac_sim/lab_*.py`).

**Re-running play in IsaacLab/robot_lab:** the `play` scripts resolve a model via `--load_run`,
which looks under `logs/rsl_rl/<experiment>/<run>/`. Copy a folder back into that path, e.g.:

```bash
# locomotion → robot_lab checkout
mkdir -p robot_lab/logs/rsl_rl/hybriped_rough/2025-09-06_11-37-51_maxSpeed1/{exported,params}
cp models/locomotion_rough/policy.* robot_lab/logs/rsl_rl/hybriped_rough/2025-09-06_11-37-51_maxSpeed1/exported/
cp models/locomotion_rough/model_19999.pt robot_lab/logs/rsl_rl/hybriped_rough/2025-09-06_11-37-51_maxSpeed1/
cp models/locomotion_rough/params/* robot_lab/logs/rsl_rl/hybriped_rough/2025-09-06_11-37-51_maxSpeed1/params/
```

Then run the play command from [../../docs/commands.md](../../docs/commands.md).

> Only the **final** checkpoint is kept here (not the hundreds of intermediate `model_*.pt`).
> Full training runs (all checkpoints + tfevents, ~1.2–1.4 GB each) stay external in the
> IsaacLab / robot_lab `logs/`.
