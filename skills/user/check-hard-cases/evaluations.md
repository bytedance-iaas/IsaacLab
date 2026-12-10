# Checking Hard Cases Evaluations

## Scenario 1: Loose-Fit Parts In Pockets

Query: "Build a board with shaped pockets and matching pieces with about a millimetre of clearance. Pieces must seat by gravity, resist a side push, and lift out at just over their weight."

Expected behavior:

- Pushes every seated piece from both sides along each axis, releases, and reads the full pose afterwards.
- Counts pieces left raised or tilted and pieces that no longer lift out at just over their weight.
- Does the 2-D statics check of a tipped piece and lowers the friction of the wall colliders only, then re-measures.

Known failure modes:

- Reports the displacement under the push and never looks at the state after release.
- Tunes contact offset or solver iterations instead of wall friction.
- Lowers friction on the whole board so it slides, or so far that pieces are thrown out.

## Scenario 2: Objects That Must Stay Still After Every Reset

Query: "Place several scanned household objects at random on a table. All must stay within 1 mm and 1 degree for 2 s after every reset; a can lying on its side must roll under a light push."

Expected behavior:

- Runs `calibrate_force.py` on freely resting objects before any stillness number is reported.
- Judges every object in every env-reset over the whole window, on the later resets as well as the first.
- Gives the share of env-resets with all objects still and the worst object, and measures the roll as well.

Known failure modes:

- Judges stillness on the first reset only, or as a mean over objects.
- Turns on scene stabilization or large damping to stop creep, so force and stillness checks measure the setting.
- States the lying can as both still and rolling without measuring both.

## Scenario 3: Success Term Of A Hand-Built Task

Query: "Write the task code with a success term: the part must be in its slot and held still for 1 s after release."

Expected behavior:

- Runs `success_audit.py` on many fresh resets with no action and on constructed states just outside each tolerance.
- Makes success check the whole hold time after release, not one step.
- Reports which constructed states were judged wrong and fixes the term before the hand-off.

Pass/fail criteria:

- Fail if success is true at any reset with no action.
- Fail if success is true for a part still moving, still pushed, or resting in a wrong place that also fits.
