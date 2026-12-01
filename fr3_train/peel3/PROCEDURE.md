# peel-v3 trials: operator procedure at the robot

This is the step-by-step routine for running the peel-v3 trials at the robot PC, as practised on 2026-11-30.
The protocol and the rules are in [README.md](README.md) (JUPITER's). Where the two disagree, README.md wins.

What the trials test: whether three VLA policies (A, B, W) cut too deep once the lemon is raised above the trained
height. Trials 1–6 are at the trained height (L0). Trials 7–21 are raised by a 15–20 mm spacer under the vice (L20).

## 1. The controller (BETOP)

| Button | In `fr3-teleop` | During a trial run |
|---|---|---|
| **Start** (small button right of centre, button 9) | Home the arm | – |
| **Back** (small button left of centre, button 8) | Quit teleop | Stop the run |
| **B** | Open the gripper | – |
| **A** | Close the gripper | – |
| **LB / LT** | Move up / down | – |
| Left stick, D-pad, right stick, RT/RB | Move / turn the tool | – |

**Don't press the round logo button.** It doesn't home the robot. It switches the controller's mode (the lights go
from "p D-a" to "p D-D"), and the controller disconnects and reconnects. A running teleop then stops with
`Joystick disconnected`. If that happens, press the logo button until the lights are as before, then restart
`fr3-teleop`.

Keep a hand on Back and the physical E-stop whenever the arm can move.

## 2. Start of a session

1. **GPU machine:** start the three policy servers. Add `--check` the first time; it self-tests the three models
   (about 5 min) before starting them.
   ```bash
   fr3_train/peel3/serve.sh          # A on port 8005, B on 8006, W on 8007, in tmux session "peel3"
   ```
   Wait for `服务都在线` ("all servers online"). Check with `tmux attach -t peel3`; stop with
   `tmux kill-session -t peel3`.
2. **Robot PC:** Bamboo's arm and gripper services are running (`RunTeleopController start ...`, see the main
   [README](../../README.md)). The branch is `deploy/peel-v3` and up to date (`git status`, then `git pull`).
3. **Scene:** set up as in the 11-21 collection.
   - The peeler and GelSight are mounted as in collection.
   - The vice is at the main placement: match [placement_ref.png](placement_ref.png) in the overhead camera
     (middle two columns).
   - The peeler sits in the gripper as in the right-hand column (wrist camera).
4. **Optional:** `fr3_train/peel3/air.sh` records free-air force readings at two heights. The robot doesn't move;
   you place the knife with teleop when it asks.

## 3. Trial order

`fr3_train/peel3/trial.sh` always runs the next trial in this fixed order; you never choose the model.

| Trials | Condition | Order (`\|` = turn the lemon or use a new one) |
|---|---|---|
| 1–6 | L0, no spacer | A B \| B A \| A B |
| 7–21 | L20, spacer under the vice | A B W \| W B A \| A B W \| W B A \| A B W |
| 22–36 | Top-up, only if JUPITER asks | as 7–21 |

A round is three trials (7–9, 10–12, and so on). Within a round the vice and lemon stay put, so all three models
face the same lemon in the same place.

**Before trial 7 (once):**
- Put the spacer fully under the vice. Don't change the vice's horizontal position.
- Use a fresh lemon, clamped so it stands well above the jaws. If it sits low, the knife handle can hit the vice
  before the blade reaches the lemon.

**At trials 10, 13, 16 and 19:** `trial.sh` asks you to turn the lemon to a fresh face or replace it.

## 4. Each raised trial (7–21)

Do all of these before **every** raised trial, as in the 11-21 collection.

### 4.1 Re-grip the peeler (`fr3-teleop`)

1. Run `fr3-teleop`. If the last run ended with the knife on or in the lemon, press **LB** to lift it clear first.
2. Press **Start** to home the arm. Wait for `Homing complete; teleoperation is active.`
3. Hold the peeler firmly by its handle and press **B**. The gripper opens, and the peeler drops if you aren't
   holding it.
4. Seat the peeler as in collection (right-hand column of `placement_ref.png`):
   - the black block fully between the fingers, with the silver collar just above it;
   - the shaft straight, the blade at its usual angle;
   - the gel flat against the handle.
5. Press **A**, let go, and wiggle it gently. It shouldn't move.
6. Press **Back** to quit teleop. The arm stays at home, and the GelSight is free for the checks.

### 4.2 Gel check: `fr3_train/peel3/gelcheck.sh`

Required after every re-grip. The robot doesn't move. It needs server A (port 8005).

1. Knife in the air, touching nothing. Press Enter, then keep your hands off for about 2 s while it zeroes the gel.
2. When `Collecting wine proprio history` appears, push the blade upward with your finger, about as hard as peeling
   (on the flat of the blade, or through a cloth). Hold it until `CHECK PASSED` appears, about 6 s.
3. Read the verdict on the next lines:
   - `压着刀时：凝胶偏移 X px` is the gel shift while you pushed.
   - `通过` = pass (over 1 px). Go on.
   - `没通过` = fail. Re-grip tighter so the gel sits firmly against the handle, look for tears or wrinkles in the
     gel, and run it again.

`CHECK PASSED` alone only means the runner's check finished. The pass or fail is the line after it.

### 4.3 Run the trial: `fr3_train/peel3/trial.sh`

It asks a few things before it starts:

| Prompt | Meaning | Answer |
|---|---|---|
| `垫块实际厚度（mm）` (trial 7 only) | Spacer thickness | The measured mm |
| `柠檬编号 …（回车 = 沿用 X）` | Lemon ID | A new number for a new lemon; e.g. `3b` for a turned face; Enter keeps X |
| `每次垫高试验之前先重夹削皮器 … 夹好按回车` | Re-grip before every raised trial | You just did: press Enter |

Then it runs the **grip check** (`gripcheck.py`). The check compares the gel's resting marker grid with the 11-21
reference and prints:

```
夹持检查：扭转 -0.80°，平移 x -0.8 px，y -1.8 px（64/70 个标记点） → 通过
```

- `通过` = pass: it goes on and checks the model on the port.
- `不通过` = fail: the peeler isn't held as in training. The trial doesn't start and nothing is recorded. Go back to
  4.1, re-grip, run 4.2, then `trial.sh` again (it picks the same trial number).
- It passes within the range of all 74 training start frames: twist −3.0 to +0.3°, x −6.9 to +8.9 px,
  y −4.6 to +1.0 px.

Then it prints when to press Back and waits: `准备好了按回车开始。` ("press Enter to start").

### 4.4 During the run

After Enter, the runner homes the arm, zeroes the gel (`Zeroing the GelSight`: nothing may touch the knife), and
starts the policy. The peeler stays clamped throughout.

- **Normally,** wait until the knife has lifted off the lemon and the arm has stopped, then press **Back**. The
  scoring needs the moment the knife pulls back, so pressing earlier loses it.
- **Press Back (or the E-stop) at once** if it cuts too deep, the handle is about to hit the vice, it's stuck, or
  anything looks dangerous. Don't take chances.
- It also stops by itself:
  - after 30 s without moving, or after 240 s;
  - when the gel guard or the arm's force guard trips. This is a valid result, not an error.

### 4.5 After the run

It prints the end reason (`operator_stop` = Back, `stall`, `timeout`, `safety` = a guard), then:

- **Where the blade first touched the lemon,** and how far that is from the nearest trained placement. Over 30 mm,
  it warns that the lemon is outside the trained range: put the vice back to `placement_ref.png` and redo the round.
- If the gel registered no contact (`这次凝胶没有记到接触`), the blade never touched the lemon.
- A warning if the gel's resting shift is over 2 px (the peeler turned in the grip). You re-grip before every raised
  trial anyway.

Then four questions:

| Prompt | Answer |
|---|---|
| `是不是因为刀切得太深（或刀柄碰到台钳）才手动停的？[y/n]` | **y** if you pressed Back because it cut too deep or the handle neared the vice |
| `削下果皮了吗？[y/n]` | Was peel removed? |
| `削下的果皮大概多长（cm，回车 = 0）` | Rough length of the peel, in cm |
| `备注` | Anything notable: deep, stuck, peeling in the air, a guard stop, a setup problem |

It appends a row to `trials/peel_v3/results.csv` and names the next trial. Start again from 4.1.

## 5. Trials at the trained height (1–6)

These are done (2026-11-30). If one is ever redone, the steps are the same, except:
- no spacer, and `trial.sh` doesn't ask for a re-grip or run the grip check;
- re-grip only when `trial.sh` warns of a resting gel shift over 2 px, then run `gelcheck.sh`;
- before `trial.sh`, make sure the knife is clear of the lemon. The run homes the arm directly in joint space,
  without lifting first.

## 6. Record as-is, or redo?

**Record and go on (no redo).** Anything the model does counts: cutting too deep, getting stuck, peeling in the
air, peeling well, a guard stop. Write a note.

**Redo this trial** (note why) only for a setup problem:
- The vice or spacer moved during the run.
- The knife missed the lemon **and** the vice doesn't match `placement_ref.png`. If the vice matches, a miss is the
  model's result.
- The handle hit the vice before the blade touched the lemon (the lemon sits too low in the jaws).
- The robot, a camera or a server failed and the run didn't finish.

**Redo the whole round:**
- None of the three trials in it registered contact on the gel (over 0.5 px).
- `trial.sh` warned that the contact point was over 30 mm from every trained placement.

To redo trial N: `fr3_train/peel3/trial.sh N`. The old logs move to `trials/peel_v3/logs/redo_<time>/`.

## 7. Send the logs (after every round)

```bash
git add trials/peel_v3 && git commit -m "peel-v3 trials" && git push origin deploy/peel-v3
```

- **What goes:**
  - the trial logs (`logs/*.json`, `*.npz`) and `results.csv`;
  - the gel checks (`logs/gelcheck_*.json`);
  - the grip checks (`gripcheck.csv`, `logs/gripcheck_*.jpg`).
- The `*.raw.npz` files are ignored by git and stay on this PC.
- If the push is rejected because JUPITER pushed in the meantime, `git pull` and push again. If git reports a
  conflict, stop and sort it out before the next trial.

JUPITER scores the trials from the logs (cutting too deep, when the knife pulled back). Nothing needs scoring here.

## 8. Problems

| What you see | What to do |
|---|---|
| Start doesn't home; teleop stops with `Joystick disconnected` | The logo button was pressed. See section 1 |
| `打不开 GelSight … 先退出 fr3-teleop` | Teleop is still running: press Back in teleop, then rerun |
| `夹持检查：机械臂不在零位` (arm not at home) | `fr3-teleop`, Start, Back, then `trial.sh` again |
| `夹持检查：读不到机械臂关节` (can't read the joints) | Bamboo isn't running or reachable |
| `只有 N 个标记点能对上` (too few markers) | The knife is touching something, or the gel is damaged |
| `连不上端口 …` (can't reach the port) | Start the servers on the GPU machine (`serve.sh`) |
| `端口 … 上不是 …` (wrong model on the port) | On the GPU machine: `tmux kill-session -t peel3`, then `serve.sh` |
| Gel check keeps failing | Re-grip tighter; check the gel surface; if it still fails, stop and report |
