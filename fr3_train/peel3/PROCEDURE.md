# peel-v3 robot experiments: start here

For new collaborators who run the lemon-peeling experiments at the robot. Updated 2026-12-21.
中文版：[PROCEDURE_CN.md](PROCEDURE_CN.md)

This page covers the workflow that every peel-v3 experiment shares. Each experiment also has its own
`README_<x>.md` with its question, policies, trial count and order, and the questions asked after each trial. Where the
two disagree, the experiment's README wins. The script prompts are in Chinese; this page gives their meaning.

## 1. Who does what

| Who | Where | Does |
|---|---|---|
| **JUPITER** (the remote analysis agent) | the cluster | Designs each experiment and fixes its scoring rules before any trial. Writes the scripts and README. Scores the trials from the logs. |
| **GPU machine** | `10.38.32.253` for ssh; the robot PC reaches it as `172.16.0.30` | Serves the policies, one port per policy (8005, 8006, ...), in a tmux session. |
| **Robot PC + operator** | at the robot | Runs Bamboo and the trial script, sets up the scene, answers the questions, pushes the logs. |

Everything goes through the git branch **`deploy/peel-v3`** of `fr3_demo`:

```
JUPITER pushes an experiment ──► both machines: git pull
   ──► GPU machine: serve_<x>.sh          (start the policy servers)
   ──► robot PC:    trial_<x>.sh, once per trial
   ──► robot PC:    git add trials/... && git commit && git push
   ──► JUPITER scores and pushes its findings or the next experiment ──► (repeat)
```

## 2. The files of one experiment

All in `fr3_train/peel3/`. The `<x>` is the experiment's short name.

| File | What it is |
|---|---|
| `README_<x>.md` | The experiment: question, policies, order, questions, how it is scored. **Read it first.** |
| `<x>_models.sh` | Policies, ports and the fixed trial order (sourced by the two scripts below) |
| `serve_<x>.sh` | GPU machine: checks and starts the policy servers |
| `trial_<x>.sh` | Robot PC: runs the next trial, or trial N again |
| `<x>_sha256.txt` | Checksums of the policy bundles, so the GPU machine serves exactly what JUPITER tested |
| `trials/peel_v3<x>/` | Results: `results.csv`, `logs/`, and the current lemon and spacer |
| `trials/peel_v3/` | Shared by all experiments: `gripcheck.csv`, `logs/gripcheck_*.jpg`, `logs/gelcheck_*.json` |

Experiments so far:

| Name | Scripts | Dates | Status |
|---|---|---|---|
| peel-v3 | `serve.sh`, `trial.sh`, [README.md](README.md) | 11-30 – 12-01 | done |
| peel-v3rt | `serve_rt.sh`, `trial_rt.sh`, [README_rt.md](README_rt.md) | 12-09 – 12-13 | done (blocks 1–4, trials 1–60) |
| peel-v3cf | `serve_cf.sh`, `trial_cf.sh`, [README_cf.md](README_cf.md) | 12-14 | stopped at the interim check (trial 40) |
| peel-v3cf2 | `serve_cf.sh`, `trial_cf2.sh`, [README_cf2.md](README_cf2.md) | 12-15 | done (80 trials) |
| peel-v3fl | `serve_fl.sh`, `trial_fl.sh`, `README_fl.md` | from 12-15 | newest: fake lemon, 24 trials |

A finished script says so and exits; it never runs past its last trial. For example,
`trial_rt.sh` prints `60 次已全部完成` ("all 60 done"). If you see that, you started an old script:
check the experiment's README for the right one.

## 3. Rules

- **Blind.** The screen never says which policy runs. Don't look at the `model` column of `results.csv` or at the log
  file names, and don't use `SHOW=1`.
- **Branch.** Work on `deploy/peel-v3` only. Never merge it into `main`.
- **Don't edit the scripts.** That covers the order, ports, model names and `serve_peel.py`. If a script fails, push the
  error text and the logs, and let JUPITER fix it.
- **Commit only trial data**: `trials/...`. Other projects' files on this PC (for example `wam_*`) belong to their own
  branches.
- **Safety.** Keep a hand on the controller's Back button and on the physical E-stop whenever the arm can move.

## 4. The controller (BETOP)

Every current trial script needs the controller. Without `/dev/input/js0` it refuses to run.

| Button | In `fr3-teleop` | During a trial run |
|---|---|---|
| **Start / Menu** (small button right of centre) | Home the arm | – |
| **Back** (small button left of centre) | Quit teleop | Stop the run |
| **B** | Open the gripper | – |
| **A** | Close the gripper | – |
| **LB / LT** | Move up / down | – |
| Left stick, D-pad, right stick, RT / RB | Move and turn the tool | – |

**Don't press the round logo button.**
- A short press switches the mode lights (e.g. "D-a" to "D-D"). The controller disconnects and reconnects, and a
  running teleop stops with `Joystick disconnected`.
- A long press switches to Xbox mode. Then no `/dev/input/js0` appears at all.
- To recover, press it again until the lights are back as before, and check with `ls /dev/input/js0`.

## 5. Start of a session

**Both machines:**
```bash
cd ~/fr3_demo
git status          # commit or ask about any local changes first
git checkout deploy/peel-v3 && git pull
```

**GPU machine:** start the servers named in the experiment's README.
```bash
fr3_train/peel3/serve_<x>.sh --check     # first time for this experiment: checksums + self-test, then start
fr3_train/peel3/serve_<x>.sh             # later sessions
```
- **It refuses to start** while another experiment's tmux session holds the ports. It names the session; run
  `tmux kill-session -t <name>` and start again.
- **Ready** when it prints that all servers are online. Look in with `tmux attach -t peel3<x>`; leave with Ctrl-b d.
- **Missing bundle:** if a new experiment uses new policies, the README's step 0 says how to copy them to
  `/mnt/data/yurui/models/peel3/` first.
- **Checksum mismatch** (`校验值不一致`): the bundle on disk isn't the one JUPITER tested. Don't start trials.
- **Known golden-check failure:** Q2 reports `golden check FAIL: actions 2.40e-02` on this GPU. The script accepts it
  as a small numeric difference and carries on. If the script stops instead, don't start trials; push the output.

**Robot PC:**
1. **Bamboo:** on the real-time machine, `bash RunTeleopController start --robot_ip 172.16.0.2 --robot_model fr3` (see
   the main [README](../../README.md)).
2. **Scene:** peeler and GelSight mounted as in the 11-21 collection.
3. **Vice:** at the main placement in [placement_ref.png](placement_ref.png). Use the overhead camera, the middle two
   columns of the picture. To see it: `source /opt/ros/humble/setup.bash && fr3-camera-rviz`.
   - The red line on the board runs into the slot at the top of the vice.
   - The vice, the lemon and the vice handle sit as in the reference.
   - Close the viewer with Ctrl+C before the trial: a camera can only have one user.
   - On 12-15 the vice was 5–10 cm too close to the robot. That is easy to miss by eye, so compare carefully.
4. **Raised experiments:** the spacer goes under the vice only. Don't change the vice's horizontal position.
5. **Cameras on automatic exposure and white balance,** as in training. The WAM project (`wam_snap.py lock`) fixes
   them, and they stay fixed until the camera is unplugged. To check:
   ```bash
   python3 -c "import pyrealsense2 as rs; [print(d.get_info(rs.camera_info.serial_number), s.get_option(rs.option.enable_auto_exposure), s.get_option(rs.option.enable_auto_white_balance)) for d in rs.context().query_devices() for s in d.query_sensors() if s.get_info(rs.camera_info.name) == 'RGB Camera']"
   ```
   - All three lines should end `1.0 1.0`.
   - Before a new experiment, unplug and replug a camera that shows `0.0`, then check again.
   - In the middle of an experiment, don't change camera settings without asking JUPITER: the trials already run would
     no longer be comparable.

## 6. One trial

Run `fr3_train/peel3/trial_<x>.sh`. It picks the next trial number itself. Its steps, in order:

### 6.1 Start of a round

In cf and cf2, a round is four trials. At the start of a round the script asks you to:
- **Check the vice** against `placement_ref.png` and press Enter (`确认台钳位置`).
- **Turn the lemon** to a fresh face or use a new one, and enter its ID (`柠檬编号`). Use a new number for a new lemon,
  and `2b`, `2c`, ... for turned faces. Enter keeps the same lemon.

On the first trial of a raised experiment it asks for the spacer thickness in mm (`垫块实际厚度`). Within a round,
don't move the vice or the lemon.

fl has no rounds to set up. Before trial 1 only, it asks you to place the vice (no spacer) and clamp the small fake
lemon low. The fake lemon then stays put for all 24 trials.

### 6.2 Re-grip the peeler (`fr3-teleop`)

The script waits: `先在 fr3-teleop 里重夹削皮器 …` ("re-grip in fr3-teleop, quit with Back, then press Enter").

In another terminal:

1. Run `fr3-teleop`. If the knife is still on or in the lemon, press **LB** to lift it clear first.
2. Press **Start** to home the arm. Wait for `Homing complete; teleoperation is active.`
3. Hold the peeler firmly by its handle and press **B**. The gripper opens; the peeler drops if you aren't holding it.
4. Seat the peeler as in the right-hand column of `placement_ref.png`:
   - the black block fully between the fingers, with the silver collar just above it;
   - the shaft straight, and the blade at its usual angle;
   - the gel flat against the handle.
5. Press **A**, let go, and wiggle it gently. It shouldn't move.
6. Press **Back** to quit teleop. The arm stays at home and the GelSight is free for the checks.

Back in the trial terminal, press Enter.

### 6.3 Gel check (the script runs `gelcheck.sh`; the robot doesn't move)

1. Knife in the air, touching nothing. Press Enter, then keep your hands off for about 2 s while the gel is zeroed.
2. When `Collecting wine proprio history` appears, push the blade upward with a finger, about as hard as peeling.
   Hold it until `CHECK PASSED` appears, about 6 s.
3. The verdict is the line after that. `CHECK PASSED` alone only means the check finished.
   - `通过` = pass.
   - `没通过` = fail. Re-grip tighter so the gel sits firmly against the handle, look for tears or wrinkles in the gel,
     then run the trial script again (same trial number).

### 6.4 Grip check (`gripcheck.py`)

It compares the gel's resting marker grid with the 11-21 reference and prints, for example,
`夹持检查：扭转 -0.80°，平移 x -0.8 px，y -1.8 px（64/70 个标记点） → 通过`.

- **Range:** it passes within the range of the 74 training start frames: twist −3.0 to +0.3°, x −6.9 to +8.9 px,
  y −4.6 to +1.0 px.
- **`通过` = pass.**
- **`不通过` = fail.** The peeler isn't held as in training. Nothing is recorded. Re-grip (6.2) and run the script
  again.
- **It must be taken at home.**
- **When:** cf and cf2 ask for a re-grip and grip check before every trial. fl asks only before trial 1, after a failed
  gel check, and after the peeler has turned in the grip.

### 6.5 Model check, then the run

- **Model check:** the script asks the server on the trial's port which model it runs. If it's the wrong one, it
  doesn't run (see section 9).
- **Press Enter to start.** The runner homes the arm, zeroes the gel (`Zeroing the GelSight`: nothing may touch the
  knife), and starts the policy. The peeler stays clamped throughout.
- **Normally,** wait until the knife has lifted off the lemon and the arm has stopped, then press **Back**. The scoring
  needs the moment the knife pulls back, so pressing earlier loses it.
- **Press Back (or the E-stop) at once** if it cuts too deep, the handle is about to hit the vice, it's stuck, or
  anything looks dangerous.
- **fl only:** if the knife strokes in the air, let it finish. That is what this experiment measures.
- **It also stops by itself:**
  - after 30 s without moving, or after 240 s;
  - when the gel guard or the arm's force guard trips. That is a valid result, not an error.

### 6.6 After the run

The script prints:
- **The end reason:** `operator_stop` = Back, `stall`, `timeout`, `safety` = a guard.
- **A run with 0 steps is not a trial.** `这一次机器人一步都没有执行`: the logs go to `logs/fault_*`, nothing is
  recorded, and you simply run the script again.
- **A gel-at-rest warning** over 2 px means the peeler turned in the grip. Re-grip before the next trial; the fl
  script will ask for it.
- **Where the blade first touched the lemon,** and its height. In fl, the first contact must be at or below 85 mm.
  Otherwise the script sets everything aside: clamp the fake lemon lower and start again from trial 1.

Then the questions. In cf2 they are:

| Prompt | Answer |
|---|---|
| `是不是因为刀切得太深（或刀柄碰到台钳）才手动停的？` | **y** if you pressed Back because it cut too deep or the handle neared the vice |
| `刀是不是在空中（没碰到柠檬）就开始削的动作？` | **y** if it started the peeling stroke in the air |
| `下刀的位置是不是没对准柠檬 …？` | **y** if it landed beside the lemon, poked its side, or the handle touched first |
| `削下果皮了吗？` | Was peel removed? |
| `削下的果皮多长（用尺量，cm，一位小数）` | If peeled: the length measured with a ruler, e.g. `1.8` |
| `… 但削得太浅 … 是这样吗？` | If not peeled: **y** if it touched in the right place but only grazed the skin |
| `备注` | Anything notable. Enter skips |

fl asks only for the note. **Answer what you saw, carefully.** The results file is append-only, so an answer can't
be corrected in place. If you typed a wrong answer, write down the trial number and the correct answer, and put them in
the commit message when you push.

### 6.7 End of a round (cf, cf2)

The script checks the round and says whether it stands or must be redone. It must be redone if:
- none of the four trials registered contact on the gel;
- the median contact height is below 98 mm;
- a contact point is over 30 mm from every trained placement.

To redo, run the four trial numbers it lists, one by one: `trial_<x>.sh <N>`.

## 7. Record as-is, or redo one trial?

**Record and go on.** Anything the policy does counts: cutting too deep, getting stuck, stroking in the air, peeling
shallow, peeling well, a guard stop. Write a note.

**Redo the trial** (`trial_<x>.sh <N>`; the old logs move to `logs/redo_<time>/`) only for a setup problem:
- The vice or the spacer moved during the run.
- The handle hit the vice before the blade touched the lemon (the lemon sits too low in the jaws).
- The robot, a camera or a server failed and the run didn't finish.
- The knife missed the lemon **and** the vice doesn't match `placement_ref.png`. Put the vice back first. If the vice
  matches, the miss counts: answer **y** to the "missed" question.

## 8. Sending results, and hearing back

You can stop at any point: the next `trial_<x>.sh` continues from the next trial. Push whenever you finish a stretch.
The script prints the command at the end, for example:

```bash
git add trials/peel_v3cf2 trials/peel_v3 && git commit -m 'peel-v3cf2 trials 1-N' && git push
```

- **What goes:** `results.csv`, the trial logs (`*.json`, `*.npz`), and the gel and grip checks. The `*.raw.npz`
  files are gitignored and stay on this PC.
- **Push rejected** because JUPITER pushed meanwhile: `git pull --rebase`, then push again. On a conflict, stop and
  sort it out before the next trial.
- **Tell JUPITER what it can't see,** in the commit message: who ran the trials, wrong answers, setup changes,
  anything odd.
- **JUPITER's reply** comes as commits on the same branch. `git pull`, then read `git log -3` and the newest
  `README_<x>.md`.

## 9. Problems

| What you see | What to do |
|---|---|
| `找不到控制器（/dev/input/js0）` | Plug the controller in, or switch it back from Xbox mode (section 4). Check with `ls /dev/input/js0` |
| Teleop stops with `Joystick disconnected` | The logo button was pressed (section 4) |
| `打不开 GelSight … 先退出 fr3-teleop` | Teleop is still running: press Back in teleop, then press Enter again or rerun |
| `夹持检查：机械臂不在零位` (arm not at home) | `fr3-teleop`, Start, Back, then run the script again |
| `夹持检查：读不到机械臂关节` (can't read the joints) | Bamboo isn't running or can't be reached |
| `只有 N 个标记点能对上` (too few markers) | The knife is touching something, or the gel is damaged |
| Gel check keeps failing | Re-grip tighter, check the gel surface. If it still fails, stop and push the logs |
| `连不上端口 …` (can't reach the port) | The servers aren't running: start `serve_<x>.sh` on the GPU machine |
| `端口 … 上不是这次该测的模型` (wrong model) | Another experiment's servers are running: on the GPU machine, kill that tmux session and start `serve_<x>.sh` |
| `60 次已全部完成` or similar, before you started | You ran an old experiment's script (section 2) |
| A run stops right away with 0 steps | Not recorded (6.6). Run the script again. If it keeps happening, push the logs |
| Camera pictures darker or differently coloured than `placement_ref.png` | Fixed camera settings (section 5, item 5) |
| `No space left on device` | The root disk is small. Large data belongs under `/home/data` (`~/data` links there). Don't delete trial logs |
