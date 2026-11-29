# Door knob unlock feedback

The collector preserves the physically demonstrated normal sequence: tool
rotation 45° for 3 seconds, then 47° for 0.8 seconds. The returned measured state
must show handle angle ≥43.5°, latch travel ≥0.0154 m, and both intended knob
contacts ≥3 N before pulling. A commanded target or an earlier measured peak
cannot substitute for this gate. The physical handle limit remains 45°.

## Experimental recovery and early stop

49° and 51° tool commands remain finite experimental fallbacks, each lasting
0.8 seconds at the original grasp position. They did not recover the preserved
H_E002/H_K002 placements. Recovery is permitted only
when the normal 45°→47° observations show positive progress in **both** handle
angle and latch travel. Each extra increment must also improve both measured
values; a stall, regression, invalid feedback, or lost intended contact stops
the attempt immediately. There is no tolerance that relaxes the success gate.

The first increment whose post-command state passes the original gate ends
unlocking. Its final tool pose is retained for the following hinge pull. The
subsequent intended contacts, door following, final opening and complete
recording audits still determine whether the expert is usable. Recovery does
not itself approve a source or establish that its placement generalizes.

`expert_parameters` and `command_manifest.json` record policy schema v3, the
51° command cap, and the historical `experimental_not_physically_validated`
label. Later physical evidence is recorded separately below; the source's
original provenance is not rewritten. The manifest
also records attempted angles, actual angle/latch feedback, deltas, the last
command angle and `stop_reason`. Failed recordings remain intact.

## Preserved fresh03 failure evidence

| Source | Tool command | Actual tool rotation | Physical handle | Latch |
|---|---:|---:|---:|---:|
| H_E002, +21° / 0.642 m | 47° | 46.318° | 42.534° | 15.128 mm |
| H_E002 | 49° | 48.342° | 42.165° | 14.997 mm |
| H_E002 | 51° | 50.369° | 38.968° | 13.860 mm |
| H_K002, −16° / 0.642 m | 47° | 46.218° | 43.315° | 15.405 mm |
| H_K002 | 49° | 48.379° | 39.320° | 13.985 mm |
| H_K002 | 51° | 50.327° | 38.955° | 13.855 mm |

Both recordings maintained ≥3 N on both knob fingers throughout the recorded
unlock phase. Camera clearance stayed above 87 mm and non-finger contact force
was zero. Contact force therefore did not establish torque transmission:
the tool continued rotating while the knob and latch regressed. This supports
slip or compliance as the failure mechanism, without uniquely identifying the
friction mechanism. Replaying the saved command responses through the current
CPU controller stops both attempts at 49° and refuses a 51° command; that replay
is not a new physical attempt.

The actual failed data lives under
`generated/door_teaching/holdout_H_{E002,K002}_20261002_fresh03/`.
The machine report is
`generated/door_quality/fresh03_unlock_feedback_diagnosis_20261002.json`.

## Why there is no added same-pose confirmation

An extra 0.2-second Cartesian `pose` request was tried and then removed. In
`door_teach_session.py`, each `pose` starts its IK interpolation from measured
joint positions. Even when the requested final Cartesian target is unchanged,
its first arm command differs from the previous commanded joint target. It can
unload the drive error that was sustaining the grasp. A generic `hold` also
defaults to measured arm positions and is not an equivalent persistent-command
dwell.

H_E003 fresh01 and successful H_E001 had exactly equal normal action, state,
door, contact and safety arrays through the original unlock segment. Both
returned 43.764° / 15.565 mm after 47°. In the added confirmation, the first
recorded joint6 command jumped from −0.818519 to −0.806813 rad, near its measured
−0.806224 rad. The handle then fell below the gate. The original H_E001 instead
continued its demonstrated pull and completed the task; it does not claim a
persistent static unlocked dwell. An added manipulation cannot serve as a
neutral check of that original behavior.

The saved USD keeps a spring toward zero on the 0–45° handle joint and couples
latch travel to the handle through its mimic relationship. Thus unloading can
also reduce latch retraction. No handle limit, spring, friction, gripper force,
collision geometry, or teacher protocol was changed for the feedback fix.

The confirmation failure remains under
`generated/door_teaching/holdout_H_E003_20261002_fresh01/`; its CPU comparison is
`generated/door_quality/unlock_pose_restart_diagnosis_20261002.json`.
Normal and experimental paths both use the original post-command measured gate
without an extra confirmation motion.

## Opt-in continuity between successful Cartesian commands

The 5.1 / 6.1 extreme-placement comparison found the same unloading pattern
inside the original A005 45°→47° source segment. Its first 47° command starts
from measured pose and rolls backward about 1.08° relative to the preceding
45° goal. Native entry plans, Cartesian targets, FK and joint following agree
closely across the two SDKs, while the handle response differs. The old
5.1 +30° / 0.65 m replay therefore remains rejected for insufficient physical
handle and latch travel even though the door subsequently opens. The 5.1
−30° knob-hold replay passes. Comparison evidence is in
`generated/door_quality/isaac51_extreme_diagnostics_20261002/edge30_version_comparison.json`.

`--unlock-command-continuity` is a **default-off experimental option** for
fresh experts. Only subsequent 47°/49°/51° unlock requests use
`interpolation_start=previous_commanded`. The initial 45° and following hinge
pull retain the measured start. The teacher commits the prior Cartesian goal
and final commanded joints only after the entire pose and its safety checks
finish successfully. A different request frame, missing cache, intervening
motion or episode operation, preflight failure, or execution exception clears
or rejects the continuation. Observing or snapshotting a paused session keeps
the cache. The original IK, speed, camera, arm-contact and measured unlock
checks still apply.

The command, collector metadata, feedback audit and runner report all save
the option. Existing NPZ/HDF5 sources, accepted candidates and preassigned
holdout remain intact. On the measured 5.1 boundary, the first 120 Hz command
changes from a −0.997° rollback to a +0.0208° advance. Both isolated Python
profiles passed 53 focused CPU tests; an independent code review found no
blocking issue for controlled physical validation. These CPU checks establish
command behavior. The actual fresh 5.1 recording and subsequent dual-version
replay results are reported separately below.
CPU evidence is in
`generated/door_quality/unlock_command_continuity_cpu_20261002.json`.

## Actual fresh 5.1 source and dual-version replay

The fresh `candidate_D51_E30_CONT001` was actually recorded at +30° / 0.65 m
with the option enabled, original A005 edge geometry, 60 N / 3000 N/m gripper
and rigid mimic. It needed the finite recovery: 47° alone still failed.

| Commanded tool angle | Measured handle after command | Measured latch |
| --- | ---: | ---: |
| 45° | 39.5562° | 14.0688 mm |
| 47° | 40.7999° | 14.5110 mm |
| 49° | 42.4552° | 15.0998 mm |
| 51° | 44.0290° | 15.6595 mm |

Both measurements improved before each recovery command, intended knob
contact remained valid, and the final measured feedback passed the original
43.5° / 15.4 mm gate. The expert completed 1,972 frames, final door 33.6309°,
minimum camera clearance 13.8183 mm and zero non-finger arm contact. Both
videos were fully decoded once and six source stages were actually viewed.
Formal source review is agent-reviewed, human-pending. The source recording,
actual requests, feedback, independent image notes and formal review remain in
`generated/door_teaching/diagnostic51_edge30_continuity_20261002_fresh01/` and
`generated/door_quality/fresh51_edge30_continuity_source_execution_20261002/`.

That successful source does **not** establish successful SkillGen replay:

| Replay profile | Frames | Handle maximum | Latch maximum | Final door | Full QC |
| --- | ---: | ---: | ---: | ---: | --- |
| Sim 5.1 / Lab 2.3 | 2,080 | 42.2188° | 15.0157 mm | 33.9873° | Fail: no valid unlock |
| Sim 6.1 / Lab 3.0 | 2,081 | 45.0000° | 16.0000 mm | 30.9433° | Pass |

Both use the same new verified HDF5, absolute geometry, initial source scene
and inherited blue v1 appearance. Replay draw seed 0 preserves that existing
appearance and light intensity instead of applying its multiplier a second
time. Both initial native connections and final edge contact succeed; door
opening does not override the failed 5.1 unlock gate. The two full QC reports
are under `generated/door_quality/fresh51_edge30_continuity_diagnostics_20261002/`.
These new source/replays are separate diagnostics and do not change the
accepted 101 candidates and 20 independent holdout trajectories.

This establishes one successful physical source recovery and a passing 6.1
replay, while the 5.1 extreme replay remains unsupported. The continuity
option stays default-off. Fresh source timing and contact physics differ from
SkillGen replay, so success cannot be attributed to continuity alone or
generalized to every placement. Existing measured and commanded EEF fields
remain separate: source `target_eef_pose` is FK of the **joint action**, and
both official Lab generators use that target sequence. No missing-target fix,
physics change or relaxed quality gate is warranted merely by this failure.

## Explicit source CPU physics replay

The target-chain comparison subsequently excluded a lost command target:
source unlock frames 696:858 align with replay 700:862, with action-FK residuals
at most 1.24e-7 m / 9.44e-6 degrees. Source row 850 measured 43.5465 degrees
while replay row 854 measured 38.3284 degrees despite matching commands.
The source teacher used CPU PhysX, MBP, CCD and Core/Sim5.1 schema defaults;
Lab replay used GPU dynamics, GPU broadphase and different CCD, bounce and
friction-correlation settings. These are recorded configuration differences,
not proof that any one parameter caused the failure. CPU evidence is in
`generated/door_quality/fresh51_skillgen_target_chain_20261002/target_chain_receipt.json`.

`--physics-profile source_cpu` explicitly restores the reviewed source scene
settings. It selects CPU before Kit startup, keeps the authored gravity and
original collider/material/drive settings, and rejects mismatching live
device, scene properties, 120 Hz or original material bindings after reset.
Missing source attributes use the reviewed Core/Sim5.1 baseline rather than
the replay SDK's defaults. RTX rendering and native cuMotion still use GPU
where required. The existing `lab_default` remains the default, preserving
the accepted main dataset's execution configuration. See
[the migration guide](../migration.md#明确区分运行版本与物理配置).

The same D51 source at +30 degrees / 0.65 m with inherited blue appearance
now passes separate `source_cpu` replays in both SDKs:

| SDK | Frames | Handle maximum | Latch maximum | Final door | Camera clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sim5.1 / Lab2.3 | 2,102 | 43.6744 degrees | 15.5334 mm | 34.0416 degrees | 13.7779 mm |
| Sim6.1 / Lab3.0 | 2,098 | 43.5357 degrees | 15.4841 mm | 33.9594 degrees | 13.7704 mm |

Both report zero non-finger arm contact and preserve all 62 original physical
material bindings. Both videos per SDK were fully decoded once. Six wrist
stages and overview gap/final frames in each SDK were actually viewed and
recorded as agent-reviewed, human-pending. Actual runtime evidence, full
QC and agent/human-pending visual review are in
`generated/door_quality/source_cpu_same_source_diagnostics_20261002/`.

This comparison changes several runtime settings together. It establishes
successful source-compatible replay of this case; it does not isolate a
single contact mechanism or certify every placement. Sim6.1's handle margin
is only 0.0357 degrees and latch margin 0.0841 mm; this does not establish a
persistent static unlocked dwell or robust success across perturbations.
The earlier default
replay failures remain intact, and these diagnostics are outside the main
101 candidate / 20 holdout dataset. The separate command-continuity option
remains default-off.

## Focused validation

`test_door_expert_planning.py` tests the normal sequence, bounded early success,
partial unlock, historical peak rejection, the two saved fresh03 regressions,
single-measurement progress, stalls, invalid feedback, lost contacts and the
absence of an added confirmation command. Teacher tests use the real ARX URDF
and saved 5.1 joint boundary to verify that the first 120 Hz continuation command
advances the prior 45° command, while the default still reproduces unloading.
They also check invalidation after intervening commands, failed IK and frame
changes. Runner tests exercise the actual opt-in CLI forwarding and provenance.
Both isolated Python 3.12 / Isaac 6.1 and Python 3.11 / Isaac 5.1 profiles passed
53 focused CPU tests. These establish controller logic and process ownership;
each new expert still requires actual recording and review.
