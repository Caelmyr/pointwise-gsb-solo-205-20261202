# GSB-205-2 交接包：SnowSection 双标尺标定 + P-205 转折巡查路线长度保证

本目录是 GSB-SOLO-205-2 任务的完整交班档案。**先读 [`REPORT-GSB205-2-交接意见.md`](./REPORT-GSB205-2-交接意见.md)**（中文正式意见，含全部数值、判定与复点清单）。

## 一句话结论

同一张 NS-01 Before-transmitted 雪剖面照片上的横向 24 mm 尺与纵向 0–81 mm 尺已分别实测、作为同一视野的联合标定 v1 留档；夹角按探头重装后的范围 **θ∈[87°,93°]** 处理。选定的转折原线 **P-205**（(100,118)→(240,305)→(540,175)）在同一标定盒内全长 **133.33–136.13 mm**，对固化限值 **L\*=140 mm 保证合格（裕度 3.87 mm）**。里程 **55/56/57/58 mm** 可能落在拐点两侧，已在 `annotated/03-corner-ambiguity.png` 标出可能段；三个顶点是确定原图点。第三把对角尺到位后用 `scripts/recheck_third_ruler.py` 按冻结原线重核。

## 目录

| 路径 | 内容 |
|---|---|
| `REPORT-GSB205-2-交接意见.md` | 正式接班意见（方法、数值、判定、复点、重核流程、边界） |
| `annotated/01-calibration-evidence.png` | 两条标尺检测、尺度区间、夹角范围示意图 |
| `annotated/02-route-overview.png` | P-205 原线、里程站、顶点、探测器缺口总览 |
| `annotated/03-corner-ambiguity.png` | 拐点两侧歧义里程与红/橙"可能段"标注（复点用，放大图） |
| `annotated/05-ambiguity-fullsheet.png` | 完整原照片上的歧义段标注（可直接打印附原单） |
| `annotated/04-guarantee-envelope.png` | 联合包络 vs 逐段叠加 vs L\* 的判定图 |
| `annotated/workbench-ui-*.png` | 本地 Workbench 中两条 verified finding 的界面核验截图 |
| `records/calibration-v1.json` | 联合标定 v1（参数盒、模型、标尺证据）——冻结 |
| `records/route-p205-v1.json` | 选定原线 P-205 像素坐标、限值、照片哈希——冻结 |
| `records/guarantee-p205-v1.json` | 联合包络、θ/限值敏感性、耦合数值、歧义站 |
| `records/ruler-evidence.json` | 标尺刻线/拟合/端点的像素检测明细 |
| `records/stations-p205-v1.csv` / `.json` | 33 个里程站的段归属与沿段候选展宽 |
| `records/workbench-bindings.json` | Workbench survey/capture/result/review/zip 的 ID 与哈希 |
| `records/snowsection-exchange-GSB205-2.zip` | SnowSection 原生证据交换包（已通过校验） |
| `records/diagonal-ruler-TEMPLATE.json` | 第三（对角）尺录入模板 |
| `records/selftest/` | 重核求解器自检产物（合成数据，非证据） |
| `reports/snowsection-field-sheet-GSB205-2.pdf` | Workbench 生成的 A4 场单 |
| `reports/native-plate-*.png` | 两条 finding 的 Workbench 原生证据板 |
| `scripts/ui_screenshot.py` | 可选：Playwright 驱动本地 UI 截图核验 |
| `evidence/` | 4 张 NS-01 原始 PNG（本档主用 frame0） |
| `scripts/run_analysis.py` | 检测 + 联合保证 + 站点映射 + 标注板生成（确定性） |
| `scripts/persist_workbench.py` | 重建 `library/` 并保存两条 verified finding、导 ZIP |
| `scripts/recheck_third_ruler.py` | 第三尺到位后的原线重核（见下） |
| `library/` | SnowSection 本地库（`survey.sqlite3` + 内容寻址 blobs） |
| `MANIFEST.json` | 全包文件 SHA-256 清单 |

## 打开 Workbench 查看已留档的测量

```bash
cd /workspace
SNOWSECTION_DATA=/workspace/field-handoff-205-2/library \
SNOWSECTION_BIND=127.0.0.1 SNOWSECTION_PORT=8428 \
python3 -m snowsection.web
```

浏览器打开 <http://127.0.0.1:8428/>，选择标题含 **GSB-205-2** 的 survey：
- *Surface scale cross-check*（两条标尺同一结果，verified，指纹 `ffa2b48a…`）
- *Measured section distance*（P-205 三点折线，verified，指纹 `1a9d27bb…`，134.533 mm）
- 可用 *Exchange* 上传 `records/snowsection-exchange-GSB205-2.zip` 做校验/恢复；PDF 场单在 `reports/`。

> 注意：仓库自带的 `./start.sh` 走 docker compose 并使用卷 `profile-library`，不指向本目录 `library/`；要看本交接档请用上面的环境变量直启，或把 `SNOWSECTION_DATA` 指向本目录后自行 compose。

## 第三把对角尺到位后

```bash
cd /workspace/field-handoff-205-2
cp records/diagonal-ruler-TEMPLATE.json records/diagonal-ruler-205-2-shiftB.json
# 编辑：填入对角尺两端像素坐标与认证长度（同一照片坐标约定）
python3 scripts/recheck_third_ruler.py records/diagonal-ruler-205-2-shiftB.json
# 真实工单限值若不是 140：追加 --limit <mm>
python3 scripts/recheck_third_ruler.py --selftest   # 可选：验证求解器
```

脚本**不会修改** `calibration-v1.json` 与 `route-p205-v1.json`；新结果写入 `records/recheck-p205-<UTC>.json` 与 `recheck-p205-latest.json`，内容包括解出的 θ 区间、P-205 新全长包络、合格判定、仍歧义的里程点与可确定位的顶点。

## 复现本档数值

```bash
cd /workspace/field-handoff-205-2/scripts
python3 run_analysis.py        # 重新生成 records/*.json/csv 与 annotated/*.png
```

依赖：Python 3.11 + numpy/Pillow/scipy（本机默认 `python3` 已具备；运行脚本不要用 `-I`，因为需要 `/opt/pointwise-env/site-packages` 中的依赖）。

## 关键口径（防止误用）

- 不要用 0.24 mm/px 单尺尺度直接估所有方向；本档结论基于两把尺各自的尺度区间与共享 θ 盒。
- 全长保证是**同一个标定三元组**在所有段上联合取最坏；逐段独立最坏相加（138.98 mm）是不一致口径，仅作对照。
- P-205 原线坐标是冻结基准；第三尺来了也按这条线重核，不换线。
- `θ∈[87,93]` 与 `L*=140` 是本档显式参数；现场有更准的夹角范围或真实限值时，用 recheck 脚本替换重算。
