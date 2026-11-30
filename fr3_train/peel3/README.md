# 削柠檬第三轮真机（peel-v3，2026-11-30）

**目的**：柠檬垫高到训练范围之外时，三个 VLA 在接触后会不会往柠檬里扎。

| 代号 | 模型 | 是什么 | 端口 |
|---|---|---|---|
| A | pi05_peel3_a_s0_9999 | 常规训练，所有传感器都在 | 8005 |
| B | pi05_peel3_b_s0_9999 | 训练时每组传感器随机缺席一半时间 | 8006 |
| W | pi05_peel3_b_nowrist_s0_9999 | 同一个 B，运行时关掉腕部相机 | 8007 |

离线预测：A 接触后停下；B 在垫高的柠檬上继续往下切（它靠腕部画面里桌面的远近判断高度）；W 停下。

## 0. 准备（两台机器都做）

```bash
cd <fr3_demo>
git status                                   # 有未提交的改动先 commit
git fetch origin && git checkout deploy/peel-v3 && git pull
```

- **模型**：在 GPU 机的 `/mnt/data/yurui/models/peel3/` 下，三个包要在同一个文件夹里，W 的 `params` 是指向 B 的链接。换了位置就设 `MODELS=<文件夹>`。
- **机器人现场**：削皮器和 GelSight 的安装方式、`config.toml` 的 `[gel]` / `[tactile]`、起始位姿、台钳夹柠檬，都和 11-21 采集时一样。
- **台钳放在主摆放位置**：29 条训练回放里有 9 条用的这个位置，模型只在训练过的位置附近找得准柠檬。对照 `placement_ref.png`，在第二外部相机（俯视，中间两列）里让台钳和柠檬的位置、朝向、红线的相对位置都对上；削皮器在夹爪里的位置对照最右列（腕部相机）。垫高时只在台钳下加垫块，水平位置不动。

## 1. GPU 机（10.38.32.253）

```bash
cd <fr3_demo>
fr3_train/peel3/serve.sh --check      # 第一次带 --check：先自检三个包（约 5 分钟），再起服务
```

- **应看到**：每个包都有 `self-test OK` 和 `golden check PASS`。W 还应有 `cameras declared absent: wrist_image_left`。最后打印「服务都在线」。
- **服务位置**：三个服务在 tmux 会话 `peel3` 里，关掉终端也不停。
  - 查看：`tmux attach -t peel3`
  - 停止：`tmux kill-session -t peel3`
  - 再次启动不用带 `--check`。

## 2. 机器人电脑

```bash
cd <fr3_demo>
fr3_train/peel3/air.sh                # 可选，约 1 分钟，机器人不动；不做也行
fr3_train/peel3/trial.sh              # 每次试验运行一次，共 21 次
```

**`air.sh`**（可选）：按提示把刀停在柠檬顶面上方、不碰任何东西，再竖直抬高约 40 mm，每个位置记 3 次力读数。距离目测即可，实际高度从记录的关节角算。做了的话，回传时多加一条 `git add -f trials/peel_v3/logs/air_*.raw.npz`（几个小文件，里面有关节角）。不做的话，JUPITER 改用试验日志里接触前的力读数比较两个高度。

**`trial.sh`** 自动按下表的顺序取下一次，每次做五件事：
1. 告诉你这次要摆什么：放垫块、换柠檬或转面。
2. 检查对应端口上的模型是不是这次该测的，不对就不跑。
3. 你按回车后开始跑。**等刀抬起、离开柠檬、手臂停下以后再按 Back**，因为「什么时候收刀」要从日志里算，提前按就看不到了。卡住、扎得太深或有危险，随时按 Back 或急停。停滞 30 秒或超过 240 秒会自动停。
4. 问三个问题：削下果皮没有、多长、备注。
5. 写一行到 `trials/peel_v3/results.csv`。

重做某一次用 `fr3_train/peel3/trial.sh <序号>`，旧日志会自动挪到 `logs/redo_*`。

| 序号 | 条件 | 顺序（`\|` 处转面或换柠檬） |
|---|---|---|
| 1–6 | L0：训练高度，不加垫块 | A B \| B A \| A B |
| 7–21 | L20：台钳下加 15–20 mm 垫块，水平位置不动 | A B W \| W B A \| A B W \| W B A \| A B W |
| 22–36 | 补测，只有 JUPITER 那边说要补时才做 | 同 7–21 |

- **第 2 次之后先看一眼**：A 和 B 在训练高度上都应该能碰到柠檬并削。连这个都做不到，先查安装方式、GelSight 归零、起始位姿，不要往下跑。
- **"Zeroing the GelSight" 时**：刀不能碰任何东西。
- **重新夹削皮器**：`trial.sh` 每次结束会看凝胶在刀悬空时还剩多少偏移。超过 2 px（训练时 90 % 在 1.4 px 以内）说明削皮器在夹爪里转了，它会提示；下一次之前按 `placement_ref.png` 最右列重新夹（B 打开、A 合上）。凝胶保护每次开跑都会重新归零，但削皮器转了以后刀刃的位置会变（刀尖处可差约 1 cm），所以要重夹。
- **安全**：凝胶保护保持开启；操作员手不离 Back 键和急停。

## 3. 回传（每做完一批）

```bash
git add trials/peel_v3 && git commit -m "peel-v3 trials" && git push origin deploy/peel-v3
```

- 提交的是 `*.json`、`*.npz` 和 `results.csv`。
- `*.raw.npz` 被 .gitignore 排除，留在本机，不用传。
- 判分（扎深、按时收刀）在 JUPITER 上用这些日志自动算，规则已在试验前定好，机器人这边不用算。

## 给机器人电脑上的 agent

- 只按上面的步骤运行。不要改 `trial.sh` 里的顺序、端口和模型名，也不要改 `serve_peel.py`。
- 第 0 步之外不要切换分支；提交只推到 `deploy/peel-v3`，不要合并到 main。
- 出错时把报错原文和对应的 `trials/peel_v3/logs/*` 一起提交并推送，不要自己改脚本绕过去。

| 现象 | 原因和处理 |
|---|---|
| `serve.sh` 报「不是 deploy/peel-v3」 | fr3_demo 还在旧分支：做第 0 步 |
| `serve.sh` 报缺少某个包 | 三个包不在同一个文件夹，或 W 的 params 链接断了 |
| W 的 `golden check FAIL` | 服务端代码不是本分支的 |
| `trial.sh` 报「连不上端口」 | GPU 机上服务没起来：在 GPU 机运行 `serve.sh` |
| `trial.sh` 报「端口上不是 …」 | 端口和模型对不上：`tmux kill-session -t peel3` 后重新 `serve.sh` |
| 显存不够、三个服务起不来 | 设 `GPUS="0 1 1"` 把它们分到不同卡上；或者一次只起一个：`tmux kill-session -t peel3; ONLY=B fr3_train/peel3/serve.sh`，每次换模型时重起一次（`trial.sh` 会核对模型名） |
