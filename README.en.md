# ARX R5A / B2+ARX door experiments

The fixed-base reference uses an ARX R5A, a round knob and a spring latch in Isaac Sim 6.1 / PhysX. The feedback expert uses cuRobo for the free-space transit. Contact, release and opening are evaluated from simulated forces and joint motion. Arm velocity is checked at 120 Hz.

[Design v2.2](docs/door/redesign_plan_20261128.md) · [Experiment report](docs/door/redesign_results_20261129.md) · [Pipeline commands](README.md) · [Assets](assets/README.md)

Install the package with `python -m pip install -e .` in a Python 3.12 environment. The eight numbered scripts cover partition freezing, seed acquisition, AutoData generation, recovery, LeRobot export, policy serving, simulation evaluation and shadow inference on recorded hardware observations.

The model consumes wrist and ego RGB plus mount-frame proprioception. Supervised targets and executed actions are stored separately. Recovery trajectories retain their full executed sequence for physical replay. Training clips contain consecutive valid labels. The Slurm entry point verifies the audited DAgger data and the five-site student evaluation before transferring a single LoRA job. Archived workflows and earlier documentation are in `legacy/`.
