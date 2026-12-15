# 削柠檬真机：假柠檬实验（peel-v3fl，2026-12-15）

**要证明的一件事**：重定时的策略碰到柠檬才开始削，普通策略降到平常的高度就开始削。

**怎么做**：把一个小假柠檬夹得比训练时都低（刀碰到它的高度不超过 85 mm；训练时最低是 86 mm）。按上面的说法：
- 普通策略（A、C、E）会在假柠檬上方的空中开始来回削；
- 重定时策略（P2、Q2、E2）会继续往下降，碰到假柠檬才开始来回削。

不削皮，不回答判断题。有没有在空中削，由 JUPITER 从日志里自动算。

**规模**：24 次 = 6 轮，每轮 4 次（两个普通种子 + 两个重定时种子），六个策略各 4 次，顺序事先固定、不显示。每次约 1–2 分钟，全程约 1 小时。

## 0. 第一次之前：把三个新包拉到 GPU 机（只做一次）

C、E、E2 是在 Leonardo 上训练的，每个约 6 GB。照第二批的办法：从自己的电脑 `ssh -A` 进实验室 GPU 机，再从 Leonardo 拉到 `/mnt/data/yurui/models/peel3/`：

```bash
for b in pi05_peel3_a_s1_9999 pi05_peel3_a_s2_9999 pi05_peel3_ar2_s2_9999; do
  rsync -a <Leonardo 用户名>@data.leonardo.cineca.it:<Leonardo 上的部署目录>/$b /mnt/data/yurui/models/peel3/
done
```

完整路径在 Leonardo 的结果报告里（`handoff-rategrid` 分支 `jupiter/leonardo_results_20261215_e2/`）。E2 训好之前不能开始。

## 1. GPU 机

```bash
git pull
tmux kill-session -t peel3cf 2>/dev/null; fr3_train/peel3/serve_fl.sh --check
```

`--check` 先核对六个包的校验值，再做自检和 golden 检查（约 10 分钟），然后起六个服务（端口 8005–8010）。每个服务约占 14 GB 显存，不够时脚本会说。

## 2. 机器人电脑

```bash
git pull
fr3_train/peel3/trial_fl.sh          # 每次试验运行一次，自动取下一次
```

- **第一次**脚本会让你：台钳下不加垫块，台钳位置对照 `placement_ref.png`；把小假柠檬夹进台钳，夹低一点，**24 次之间不要动它**；然后重夹削皮器 + 夹持检查。
- **每次**：凝胶检查（按提示用手指顶住刀刃）→ 模型核对 → 按回车开始 → 刀抬起、手臂停下后按 Back → 可以写一句备注。
- **刀在空中来回动不用管**，让它做完。刀柄或刀刃要碰到台钳、卡住或有危险，随时按 Back。
- **高度检查**：第一次刀碰到假柠檬时，脚本报出高度。超过 85 mm 就说明不够低：脚本把记录挪开，让你把假柠檬夹低一些或换更小的，再从第 1 次重来。
- 结束时凝胶静止偏移超过 2 px（削皮器转了），下一次开始前脚本会让你重夹。

中途可以停，下次运行会从下一次继续。每做完一段推一次：

```bash
git add trials/peel_v3fl trials/peel_v3 && git commit -m 'peel-v3fl trials' && git push
```

跑的时候不看 `results.csv` 的 model 列和日志文件名，不用 `SHOW=1`。

## 3. 判定（试验前已定，JUPITER RUNNING_LOG 2026-12-15）

脚本 `peel3/retime/score_fl.py`（JUPITER），只用日志：
- **空中削** = 来回动作持续 3 秒以上，并且开始时刀尖比假柠檬顶面高 5 mm 以上。假柠檬顶面 = 全部 24 次里刀第一次碰到它的高度的中位数。
- **开关成立** = 普通策略（A、C、E 共 12 次）空中削的次数多于重定时策略（P2、Q2、E2 共 12 次），单侧 Fisher p ≤ 0.05；**并且**三对同种子配对（A 对 P2、C 对 Q2、E 对 E2）里，每一对都是普通策略的空中削不少于重定时的。
