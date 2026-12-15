# 削柠檬真机：单人实验（peel-v3cf2，2026-12-15）

**目的**：和 peel-v3cf 问同一个问题：柠檬垫高时，重定时新版（P2、Q2）是否比 plain VLA（A）削下更多果皮。peel-v3cf 由两位操作员做，在第 40 次的中期检查以 13 对 14 停止；这一次 80 次全部由同一位操作员完成，作为正式实验。

**和 peel-v3cf 相同的**：三个策略、三个部署包、端口 8005–8007、GPU 机上的服务（`serve_cf.sh`）、每轮 A 两次 / P2 一次 / Q2 一次、垫高、重夹、夹持检查、问题、盲评。

**不同的**：

1. **新的顺序表**（`cf2_models.sh`），和 peel-v3cf 的不同。屏幕上照旧不显示策略。
2. **没有中期检查**：80 次全部做完再判分。
3. **凝胶检查由脚本做**：每次重夹以后 `trial_cf2.sh` 自动运行 `gelcheck.sh`（按提示用手指顶住刀刃），不过就不跑。不用再单独运行。
4. **只用控制器**：找不到控制器时脚本不跑。
5. **结果目录** `trials/peel_v3cf2`。

## 命令

GPU 机（10.38.32.253）：

```bash
git pull
tmux ls | grep -q peel3cf || fr3_train/peel3/serve_cf.sh      # 服务还在就不用重起
```

机器人电脑：

```bash
git pull
fr3_train/peel3/trial_cf2.sh          # 每次试验运行一次，自动取下一次
```

每次的流程：在 `fr3-teleop` 里重夹 → 按 Back 退出 → 回到 `trial_cf2.sh` 按回车 → 凝胶检查 → 夹持检查 → 模型核对 → 按回车开始 → 等刀抬起、手臂停下按 Back → 回答问题。每轮结束脚本检查这一轮（规则同 peel-v3cf），提示重做时按提示重做 `trial_cf2.sh <序号>`。

做到一半要停：随时可以停，下次运行 `trial_cf2.sh` 会从下一次继续。每次结束一段，把结果推上来：

```bash
git add trials/peel_v3cf2 trials/peel_v3 && git commit -m 'peel-v3cf2 trials 1-N' && git push
```

跑的时候不看 `results.csv` 的 model 列和日志文件名，不用 `SHOW=1`。

## 判定（试验前已定，JUPITER RUNNING_LOG 2026-12-15）

只用这 80 次。三条都满足才算「有帮助」：(1) 削下次数 P2 + Q2（40 次）对 A（40 次），单侧 Fisher p ≤ 0.05；(2) P2 和 Q2 各自削下的比例都不低于 A；(3) 每次平均果皮长度（没削下记 0）P2 + Q2 高于 A。
