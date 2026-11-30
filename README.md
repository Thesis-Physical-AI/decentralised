# decentralised

A simulated Hiwonder PuppyPi quadruped in Isaac Sim 6.x, plus a Python environment with the
[SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct) vision-language model.

## Architecture (target design)

![Architecture](docs/architecture.png)

This repo is the edge side of the system. It targets the PuppyPi (`puppypi_1`): it will execute steps dispatched by
the Mission Orchestrator in the [centralized](../centralized) layer and report each step's result back so the
orchestrator can replan. **Today it runs only in Isaac Sim on the workstation**; the diagram shows the target
design, not the current state. It is generated from [`docs/architecture.dot`](docs/architecture.dot):

```bash
dot -Tpng -Gdpi=150 docs/architecture.dot -o docs/architecture.png
dot -Tsvg docs/architecture.dot -o docs/architecture.svg
```

So far: the PuppyPi gait driver (`puppy_agent/gait.py`, without ROS yet) and an experimental step-executor prototype in which the
VLM answers closed visual questions and can choose navigation goals, running under an emulated Raspberry Pi 5 profile
([`docs/ONBOARD_VLM.md`](docs/ONBOARD_VLM.md)). ROS 2 and Nav2 are planned.

## Persistent recovery

Persistent recovery is available with `run_prototype.py --dispatch <plan.json>
--session-dir <new-directory>`. The same simulator waits at an idle checkpoint
for validated revision activation; normal runs without this flag remain one-shot.
The centralized dashboard drives this protocol. See
[recovery lifecycle and limits](../centralized/RECOVERY.md).

## Run a visible feedback-and-replanning demo

For the full **plan → execute → report → replan → continue** workflow, start the
central dashboard rather than running `run_prototype.py` directly:

```bash
cd ../centralized
.venv/bin/python mission_dashboard.py
```

Open <http://127.0.0.1:8787>, enter a mission, choose **Isaac Sim**, and leave
**Continue validated recoveries automatically** checked. Choose **Ground truth**
for a baseline run that does not need the VLM server, or **VLM camera** to test
live visual control. Select **Run mission**. Isaac Sim should open visibly; do
not add `--headless`.

The dashboard plans and validates the mission, launches Isaac Sim once, then
ingests the execution report. If a step blocks, the robot pauses in the same
scene while the central layer proposes and validates a revision. Eligible
revisions continue in that simulator session. If the planner needs clarification
or a proposal fails a safety/goal-preservation check, answer or review it in the
dashboard; the robot stays paused until then. Recovery is bounded, and it may
stop for review instead of activating an unsafe or unsuitable plan.

This needs the centralized repository's configured environment and Gemini API
key, a built Isaac Sim at the path expected by the dashboard, and (for VLM mode)
the edge model and dependencies. The dashboard shows progress and stores artifacts
under `../centralized/outputs/dashboard/`. Do not run another simulator mission
at the same time.

The direct `run_prototype.py --dispatch ...` command is still useful for a
standalone execution test, but without `--session-dir` it runs only one dispatch
and does not invoke central feedback or replanning. The dashboard supplies the
session directory and coordinates the full loop.

Room movement uses a mapped room waypoint, without visual object-arrival checks.
In the single-room simulator, a room without a waypoint is already the robot's
current region; that movement completes without driving. Multi-room destinations
without waypoints are rejected. Room inspection still requires a visual observation.

For the first central-to-edge integration boundary, see the
[dispatch adapter contract notes](docs/DISPATCH_ADAPTER.md).

## ROS 2 + Nav2 robot side

`run_edge.sh` runs the robot as ROS 2 nodes: the Isaac Sim host (`sim/sim_host.py`: gait, odometry,
lidar, camera, `/clock`), Nav2 with a static world map or slam_toolbox (`ros/puppy_nav/`), and the edge
agent (`edge_agent.py`), which executes the dispatch through Nav2 actions. Two map modes:

- `--map world`: oracle baseline. Nav2 plans on a map rasterised from the world file and steps use its
  approach poses.
- `--map slam`: autonomous. The robot maps from scratch and its start is the map origin. It never sees world
  coordinates (`semantic_map.without_positions`), explores frontiers while the VLM watches, asks about entities
  by name only, confirms sightings from a second viewpoint and keeps landmarks for the session.

After each run, `score_run.py` writes `metrics.json`: outcome correctness, path, approach and landmark error,
Nav2 recoveries, clearance, VLM precision/recall, and SLAM coverage and pose error. It uses simulator truth
from the rosbag, which the agent never reads. `centralized/analysis/compare_runs.py` aggregates runs.
Commands: `commands.md` section 4.

## Contents

### Optional generic quadcopter

`sim/worlds/puppy_drone.json` adds `drone_1` alongside PuppyPi in the same stage
and physics clock. `run_drone_demo.py` tests takeoff, hover, waypoint flight,
return and landing while PuppyPi walks. It saves telemetry, results and a hover
screenshot. See `commands.md` section 5 for the visible demo and ROS controls.

The drone is a generic four-propeller body with a front camera, collision shapes,
gravity, aggregate thrust and attitude torque. Its configurable mass and dimensions
are placeholders: RDDRONE-FMUK66 identifies the real flight-controller board,
not the unidentified airframe. The simulation controller is not PX4 and does not
model individual motor dynamics, downwash, battery or FMUK66 firmware.

With this world, `sim_host.py` also publishes `/drone_1/odom`, `flight_state`,
`safety` and `camera/image_raw`; `takeoff`/`land` services and world-frame `cmd_pose`
control flight. Setpoints are limited by altitude and arena bounds; there is no
aerial obstacle planner yet. Nav2 continues to control only PuppyPi.
The central dashboard, drone mission executor and multi-robot recovery activation
are not connected to these flight controls yet. Existing worlds without a `drone`
entry retain PuppyPi-only behaviour.

| Path | What it is |
| --- | --- |
| `run_prototype.py` | **Experimental:** runs mission steps through the step executor in Isaac Sim, with SmolVLM or ground-truth perception. Calibrated VLM thresholds per model are in `THRESHOLDS`. |
| `puppy_agent/` | Step executor, Nav2-shaped navigation interface, perception interface, gait and IK. Plain Python, unit-tested. |
| `sim/` | Isaac Sim driver for the prototype (velocity-driven gait, front camera) and world files. |
| `vlm_server/` | SmolVLM perception server over local HTTP, under an onboard-computer profile: single closed questions (visible? left/center/right? near?), and `/ask` for a whole question set about one frame of the live camera feed (open answers in words plus scored ones). Live view at `/view`. Onboard-computer profiles (workstation GPU, emulated Raspberry Pi 5) are in `PROFILES` in `smolvlm_server.py`. |
| `missions/` | Example mission steps in contract v0.1 form. |
| `tests/unit/` | GPU-free tests: `python -m pytest -q tests/unit`. |
| `puppy_isaac/` | The PuppyPi robot as USD, converted from URDF. Physics lives behind a `Physics` variant (`physx`, `mujoco`, `physics`, `none`). |
| `install.sh` | One-shot setup: Python venv, requirements, SmolVLM weights. |
| `requirements.txt` | Pinned Python dependencies for the VLM venv (torch, transformers, accelerate, huggingface_hub, ...). |
| `docs/` | Architecture diagram (`architecture.dot` source, rendered `.png` / `.svg`), prototype and onboard-VLM notes. |
| `models/` | Downloaded model weights (created by `install.sh`, git-ignored). |

## Setup

```bash
./install.sh
```

This:

1. creates `.venv` and installs `requirements.txt`;
2. downloads `HuggingFaceTB/SmolVLM-Instruct` into `models/SmolVLM-Instruct` (about 4.5 GB; re-running resumes an interrupted download);
3. checks that torch can see the GPU;
4. checks that Isaac Sim is built at `ISAACSIM_PATH`.

Options, passed as environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `PYTHON` | `python3` | Interpreter used to create the venv. |
| `MODEL_ID` | `HuggingFaceTB/SmolVLM-Instruct` | Hugging Face model to download. For onboard (Raspberry Pi 5) use, `HuggingFaceTB/SmolVLM-500M-Instruct` is recommended ([`docs/ONBOARD_VLM.md`](docs/ONBOARD_VLM.md)). |
| `ISAACSIM_PATH` | `~/Projects/isaacsim/_build/linux-x86_64/release` | Isaac Sim release build directory. |
| `HF_HUB_DISABLE_XET` | `1` | Downloads over plain HTTP. Set to `0` to use Hugging Face's Xet transfer instead. |

The model's ONNX exports (`onnx/`, ~25 GB) are skipped, since torch/transformers only need `model.safetensors`.

Isaac Sim itself is not installed by the script: build Isaac Sim 6.x from source and point `ISAACSIM_PATH` at its
release directory. The paths below assume `~/Projects/isaacsim`; replace them with your `$ISAACSIM_PATH`.
Don't move a source build after building it: it contains absolute symlinks and `python.sh` then fails with
`No module named 'isaacsim'`.

The SmolVLM download is only needed for VLM experiments, not for the simulation.

## Running the simulation

Use Isaac Sim's own Python, not the venv. The entry point is `run_prototype.py`; for example, the
hand-authored one-room dispatch with ground-truth perception (no VLM server needed):

```bash
~/Projects/isaacsim/_build/linux-x86_64/release/python.sh run_prototype.py \
  --dispatch missions/dispatch_one_room.json --plan-revision 0 --step-timeout-s 120 \
  --perceiver ground_truth --approach map
```

Use `--perceiver vlm --approach live` with the SmolVLM server running (below) for VLM-driven control, and
`--headless` to run without a window. `commands.md` has the full plan → execute → replan sequence.

The standalone movement demo `hello_puppy.py` (stand, walk, turn, sit, wave, ...) is no longer on this branch;
it is on `main` (`git show main:hello_puppy.py`).

## Using SmolVLM

```bash
source .venv/bin/activate
```

```python
from transformers import AutoProcessor, AutoModelForImageTextToText

processor = AutoProcessor.from_pretrained("models/SmolVLM-Instruct")
model = AutoModelForImageTextToText.from_pretrained("models/SmolVLM-Instruct", dtype="auto", device_map="auto")
```
