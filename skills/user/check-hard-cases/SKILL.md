---
name: isaaclab-checking-hard-cases
description: Where hand-built Isaac Lab 3.0 scenes, mechanisms and task code pass their builder's own check and still fail a user - checks run only at one position or one load, loose fits that jam by friction, objects that drift after some resets, sleeping bodies and anti-creep settings that make stillness and force checks meaningless, success credit the agent did not earn, drawn pictures delivered as renders. Includes runnable scripts that calibrate force checks and audit success terms. Use when a scene built in code works on the easy case and its checks are about to be written, when objects drift, roll, jam or lift after resets or pushes, and again before writing the hand-off.
audience: user
status: experimental
owners:
  - v2-simulation
---

# Checking Hard Cases

## When To Use

After the scene works on the easy case and before you call a requirement met. Each line below is a way a
delivery passed its builder's check and failed an independent one. Tags: **[pod]** measured on Isaac Lab 3.0.0 /
Isaac Sim 6.1 with GPU PhysX, **[run]** seen in independent reviews of agent deliveries.

## Workflow

1. List every number in the request and what it leaves free (next section), before writing any check.
2. Once per machine, Run `scripts/calibrate_force.py --selftest` and `scripts/success_audit.py --selftest` (paths
   relative to this skill's folder). Launch every script with the Isaac Sim entry point,
   `<isaaclab root>/isaaclab.sh -p <script> ...`, from a folder you can write to (the self-test writes its logs
   to `./selftest_<script>/`): started with plain `python`, the scripts stop with "Isaac Sim is not installed"
   in the release image. A script whose self-test fails is not used; the rows it would give are
   "not checked". Run the scripts and read `--help`; do not read their source.
3. Calibrate the measurement with `calibrate_force.py` (Settings that change what a check measures). Until it
   passes, no force, hold or stillness number from the scene is evidence.
4. Check stillness after resets, and every load over its whole range (the sections below).
5. Audit success and stage terms with `success_audit.py` (Success and stage terms).
6. Write the hand-off. Each script launch prints one `FINDING` line per failure and writes a JSON with the share
   passed and the worst case; copy those numbers, do not retype them from memory.

## A requirement is met only over its whole stated range

- **Test where the user will, not where it is easiest.** For every number in the request, vary what the request
  leaves free: position and yaw over the whole reset region, load from smallest to largest and at the edges of
  the part as well as its centre, every object or joint of a kind and not one of them, start states left by an
  earlier test (displaced, tilted, partly moved) as well as fresh ones. Use the parallel envs for this:
  one env per case. State the share that passed and the worst case, never one representative number. [run]
- **After a test, look at what it left behind**: a part that still passes a coarse "in place" check can be
  wedged, tilted or stuck. Read its full pose after the load is removed, and check that the next action the
  request describes still works from that state. [run]
- **A loose fit jams by friction, and offsets or iterations do not fix it.** A part with a small clearance in a
  hole, slot or pocket, or on a post, that a side load tips will brace across the opening. One bottom corner
  rests on the floor, the other presses on the near wall, and the far face leans on the rim. Once the
  part-to-wall friction (the pair value after the combine mode) is above roughly the engaged depth divided by
  the width of the opening, that pose holds against any pull. Contact offset and solver iterations change how
  often and how deep parts jam, not whether they can. Before choosing materials, find the tilt at which the
  part braces (w·cosθ + D·tanθ = W, for part width w, opening width W, depth D) and the friction that holds it
  there, from a 2-D statics check. Keep the wall friction clearly below that value. If the real material is
  above it, lower the friction on the wall colliders only, with a combine mode that wins: lowering the whole
  part's friction lets it slide on its support. Test it in one launch: seat every part, push its top from both
  sides along each axis, release, then count parts left raised or tilted and parts that no longer lift out at
  just over their weight. Any count above zero is a fail. [pod]

## Success and stage terms

- **Stage and success logic must need the agent's own action.** Evaluate the success and stage functions on
  thousands of fresh resets before any action: a stage that is already true at reset, or becomes true from the
  reset state alone, is credit for nothing. Also evaluate them on states you construct just outside each
  tolerance (a little too high, tilted, in the wrong place that also fits, hanging partway, still moving,
  still being pushed). When the request says a state must hold for a time after release, success must check
  that whole time after release, not one step. [run]
- Run it as `./isaaclab.sh -p scripts/success_audit.py --deliv <dir> --gym <id> --cfg <module:Class> --success <module:function> --states <module:function>`.
  The states generator is yours: it yields the constructed states and whether success must be true in each.
  `A_TRUE_AT_RESET` means credit with no action; `A_WRONG_ON_STATE` names the state that was judged wrong.
  Make the term need the agent's action and every tolerance, then run it again.

## Resets

- **Stillness is a statement about every object in every reset.** Run at least a thousand env-resets, record
  each object's largest displacement, rotation and lowest point over the whole window the request names, and
  report the share of env-resets in which all objects stay in band, plus the worst object. A mean over objects
  hides the one that rolls. [run]
- **Stillness after a reset depends on the physics step, and the first reset hides it.** The first reset of a
  launch places bodies into an empty scene and is usually clean; later resets move bodies that were already
  resting, and that is where they get kicked, tip or creep. Judge stillness on the later resets. If bodies move
  there, re-measure at half the physics step (double the decimation so the control step stays the same) before
  reworking colliders or solver settings: with only the step changed, the same delivered scenes moved between
  failing and passing in both directions. A smaller step does not repair a collider that is itself unstable,
  so keep the next entry too. [pod]
- **Round bodies and scanned meshes are the ones that move.** PhysX has no rolling resistance: a cylinder or
  ball on its side cannot be both still after every reset and free to roll under a light push unless it starts
  at its exact rest height with zero velocity on a level support; say which of the two the delivery gives when
  both cannot hold. A scanned mesh resting on an SDF or many-vertex hull collider jitters and creeps; give the
  part of it that touches the support a primitive or a few-vertex convex collider. [pod][run]

## Settings that change what a check measures

- **A sleeping body reads zero motion.** PhysX puts resting bodies to sleep, and `env.reset()` can leave them
  asleep, so a hold, creep or stillness check on them reads 0 and proves nothing. Run such checks with sleeping
  off (sleep threshold 0), or give every placed body a small velocity when you write its pose, and confirm it is
  awake (lifted 1 mm, it falls back). [run][pod]
- **A setting chosen to stop creep or jitter can stop the physics instead.** On GPU PhysX, scene-wide
  stabilization (`PhysxCfg.enable_stabilization`) took most of the weight away from light bodies while they
  touched anything, while external forces still acted in full: a resting part rose under 0.6 times its weight,
  and every press, pull and push check measured that, not the scene. After turning on any such setting
  (stabilization, large damping, sleep, depenetration limits), calibrate before trusting a force check: a part
  resting on its support must stay put under an upward force of 0.98 times its weight and rise by
  F/m·t²/2 under 1.02 times. If it fails, the setting is not usable; report the creep instead. [pod]
- Run the calibration, and the 1 mm fall-back test of the entry above, as
  `./isaaclab.sh -p scripts/calibrate_force.py --deliv <dir> --gym <id> --cfg <module:Class> --objects <a,b,...>`, before
  any press, pull, push, hold or stillness number is reported. Name parts that rest freely on a flat support with
  nothing on top of them: a part that carries another, or that rocks on its support, fails for that reason and
  says nothing about the scene. A member of a rigid object collection is named `collection/member`.
  `C_ASLEEP`: the body does not answer gravity (kinematic, gravity off, asleep). `C_LIFTS_BELOW_WEIGHT`,
  `C_NOT_FREE_BODY`: a setting takes weight away or holds the body; turn off what was added to stop creep or
  jitter, not the check's thresholds.

## Pictures

- **A still is a simulator render or it is labelled a drawing.** A plot or diagram is not a screenshot of the
  scene; if rendering failed, say so in the first lines of the hand-off. Rendering works on this stack with: set
  `args.enable_cameras = True` before `AppLauncher(args)` (it is not a CLI flag); one camera per env inside the
  env namespace (`{ENV_REGEX_NS}/Cam`), since a camera outside it renders uniform grey or stops the launch;
  a 1-env launch for a full-size picture; one physics step after a reset before the first capture (the first
  frame shows the pose from before the reset); a few hundred warm-up frames for a picture that is delivered.
  [pod]

## Hand-off

- For every requirement: what was varied, how many cases, share passed, worst case, launch it came from.
- Unmet or partly met requirements, anything done by a rule instead of physics, and anything not tested go in
  the first section, each with the measured number.
- The builder's own checks do not replace an independent one: in reviews, deliveries that ran these checks still
  stated requirements as met that an independent check with other seeds and loads did not confirm.

## Validation

- Each script's `--selftest` runs it on a built-in scene with a clean body that must pass and planted faults
  (kinematic, gravity off, compliant contact, heavy damping; a success term true at reset, one with a loose
  tolerance) that must be caught. `SELFTEST ok` is required before a script's numbers are used.
- The scripts measure; they do not replace an independent review with other loads and seeds.

## Maintenance

- Every fact was measured on Isaac Lab 3.0.0 / Isaac Sim 6.1 with GPU PhysX. On Newton or another version, rerun
  the self-tests and treat the entries as unverified until they are re-measured.

## References

- [evaluations.md](evaluations.md): scenarios this skill is evaluated on.
- [Isaac Lab environment skill](../create-environments/SKILL.md): building the environment these checks run on.
