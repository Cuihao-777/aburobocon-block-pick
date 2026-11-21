# aburobocon-block-pick

> ABURobocon 2027 · 天块/地块识别与抓取目标下发

从对齐的 RGB-D 中同时识别 **20cm 天块（Sky Block，红蓝双拼）** 与 **35cm 地块（Earth Block，纯红/纯蓝）**，
给出各自的最小面积旋转外接矩形，并生成可直接下发给机械臂的抓取位姿。

```
RGB + Depth ─► 颜色分割 ─► 候选点云 ─► 欧式聚类 ─► 可见面拟合 ─► 边界检查
            ─► 面内测边长 ─► 规则判定(20/35) ─► 轮廓外接矩形 ─► 顶面位姿 ─► 抓取点 ─► 下发
```

## 1. 流程与代码对应

| 流程步骤 | 实现位置 |
| --- | --- |
| 采集 RGB 与深度图 | `skyblock/camera.py`（RealSense 实时 / 数据集回放） |
| 彩色与深度对应，提取候选物块 | `candidate.build_color_masks`（`rs.align` 已把深度对齐到彩色） |
| 候选点云，剔除背景、无效深度、离群点 | `candidate.build_candidate_cloud` |
| 分离相邻物块，拟合可见侧面 | `planes.cluster_points` / `planes.fit_visible_faces` |
| 检查边界：真实边缘 / 遮挡 / 画面截断 | `planes.check_boundary` |
| 侧面平面内测边长、估计误差 | `planes._measure_face` |
| 规则尺寸 + 容差 + 边界完整性判定 | `rules.decide` |
| 提取轮廓、最小面积旋转外接矩形 | `contour.extract_block_contour` |
| 顶面位姿 → 抓取点（相机系→基座系） | `grasp.build_targets` |
| 目标确认与去重 | `grasp.TargetConfirmer` |
| 下发 ROS 2 / TCP / JSONL | `transport.py` |

## 2. 安装

```bash
pip install -r requirements.txt
```

- 只用离线数据时可不装 `pyrealsense2`（相机后端延迟导入）。
- `rclpy` 仅在 `send.backend: ros2` 时需要（ROS 2 Humble 已自带）。
- `open3d` 缺失时会退回 scipy 实现（更慢）。

## 3. 运行

```bash
# 无相机自检：合成带真值的 RGB-D，并校验抓取位姿精度
python3 tools/simulate_scene.py --out datasets/sample --case pair
python3 scripts/run_offline.py --data datasets/sample
python3 tools/verify_pose.py --data datasets/sample

# 识别 + 生成抓取目标（离线单帧，只看不发）
python3 scripts/run_pick.py --data datasets/sample --once --dry-run

# 实时：识别 + 下发
python3 scripts/run_pick.py
python3 scripts/run_pick.py --dry-run          # 只打印消息
python3 scripts/run_pick.py --headless          # 无显示

# 录制数据集 / 标定边缘补偿
python3 scripts/record_dataset.py --out datasets/calib
python3 tools/calibrate.py --data datasets/calib --truth 0.20
```

## 4. 输出

`out/annotated.png`：绿框=天块、橙框=地块，红点为天块矩形的四个角点（0~3）。

`out/result.json`（纯视觉结果）：每个候选块含 `label / edge_cm / edge_std_cm / faces_visible /
color_ratio / boundary / corners_px`；`corners_px` 顺序固定 **tl → tr → br → bl**。

`out/target_XXXX.json`（下发给机械臂的消息）：

```json
{
  "stamp": 0.0,
  "frame_id": "base_link",
  "targets": [
    {
      "label": "sky",
      "edge_cm": 19.8, "width_cm": 21.8, "confidence": 0.98,
      "position":       [-0.272, -0.180, 1.207],
      "grasp_position": [-0.272, -0.039, 1.346],
      "quaternion": [-0.385, -0.033, -0.078, 0.919],
      "yaw_deg": 83.2,
      "feasible": true,
      "pose_source": "top_face"
    },
    { "label": "earth", "edge_cm": 34.7, "...": "..." }
  ],
  "scene": {"sky_detected": true, "earth_detected": true, "blocks": ["..."]}
}
```

- `position`：预抓取点（顶面中心沿竖直方向抬高 `approach_clearance_m`）。
- `grasp_position`：闭合点。`tool_type: gripper` 时是立方体中心（夹两侧），`suction` 时是顶面中心。
- `quaternion`：`xyzw`，工具 z 轴指向物体（朝下），x 轴沿顶面主轴。
- `yaw_deg`：基座水平面内 yaw，默认 `mod 90`（正方形对称），便于平行夹爪。
- 顺序按 `grasp.priority`（默认天块优先），同类按置信度降序。

## 5. 手眼外参

`config/default.yaml` 的 `robot.T_base_cam`（4x4，相机→基座）或 `T_base_cam_path`（`.npy`/`.json`）。
未配置时输出相机系坐标，并在每条目标的 `reasons` 里注明。

配置外参后 `robot.up_in_base`（默认 `[0,0,1]`）会被自动转到相机系，用于挑选顶面，无需手填 `up_cam`。

**eye-in-hand**：外参随机械臂位姿变化，需要每帧用当前 TF 覆盖。可在启动前把 `T_base_cam` 写成 JSON 并由上层定时刷新，或直接调用 `skyblock.grasp.build_targets(result, cfg)` 前修改 `cfg.robot.T_base_cam`。

## 6. 顶面判据（为什么不能只看"最正对相机"）

俯角接近 45° 时，顶面与正面的法向几乎同向（合成数据里 facing 分别是 0.702 和 0.711），
仅用"最正对相机"会把抓取点算到侧面上，位置偏差可达半个立方体边长。因此按优先级：

1. 有外参 → `up_in_base` 转到相机系，取 `n·up` 最大者为顶面（可靠）；
2. 无外参 → 取图像中**质心 v 坐标更小**（更靠上）的可见面（俯视假设）；
3. 两者都失败 → `pose_source: none`，目标不可抓，只输出诊断。

所以**实际部署请尽量配好外参**，或显式配置 `robot.up_cam`（相机系下的世界向上方向，例如 `[0,-0.71,-0.70]`）。

## 7. 两块同时在场的分辨方式

| 摆放方式 | 处理 | 结果 |
| --- | --- | --- |
| 并排（间隙 > `cluster.eps_m`） | DBSCAN 天然分开成两个簇，各自测尺寸 | 天块 19.8cm + 地块 34.6cm |
| 上下叠放 | 两个顶面法向平行但沿法向相差 20cm → `find_stacked_split` 按高度切成两层 | 天块 19.3cm + 地块 34.6cm |
| 紧贴（间隙 < 2cm） | 粘成一个簇、矩形退化为长方形 → 判 `unknown`，不下发 | 拒绝，不误抓 |

分辨靠的是**尺寸**，不是颜色：天块红蓝双拼、地块纯红或纯蓝，两者都用红/蓝，
颜色只能圈定候选。20cm 与 35cm 的容差带（17–23 / 32–38cm）互不重叠，
中间 27.5cm 是空档，所以只要测出来落在哪一侧就能定类。

叠放检测的两个门槛（`cluster.stacked_*`）：

- `stacked_normal_dot: 0.95`：两个顶面法向一致（并排等高不会触发，顶面与侧面正交也不触发）
- `stacked_gap_m: 0.06`：层间高度差至少 6cm（避免同一平面被 RANSAC 拆成两半时误判）

拆层后上层是小方块、下层是带洞的大方块，各自独立测量与判定。

## 8. 判定逻辑

- 天块红蓝双拼、地块纯红或纯蓝，颜色只能圈定候选，**分类靠尺寸**：20±3cm 与 35±3cm 互不重叠。
- 判定三步：点估计落入容差带 → `est ± 2σ` 能排除另一种尺寸 → 边界完整。
- 边界不完整时尺寸降级为 `unknown`，`include_unknown: false` 下不生成抓取目标（避免把被遮挡的
  35cm 地块当 20cm 抓）。

## 9. 关键参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `color.red/blue` | HSV 阈值 | 现场光照变化时重调 `s/v` 下限 |
| `cluster.eps_m` | 0.02 | 两物块间隙小于它会被粘成一块 |
| `cluster.voxel_m` | 0.006 | 抽稀加速聚类，测量仍用全分辨率点 |
| `measure.edge_bias_px` | 1.5 | **必须现场标定**（见第 9 节） |
| `measure.min_wh_ratio` | 0.88 | 低于此值视为面被遮挡/截断 |
| `rules.tolerance_m` | 0.03 | 尺寸容差 |
| `grasp.gripper_max_width_m` | 0.42 | 地块 35cm 需要 > 0.37 的开口 |
| `grasp.approach_clearance_m` | 0.10 | 预抓取点抬升 |
| `send.confirm_frames` | 3 | 连续 N 帧命中同一位置才下发 |
| `send.backend` | stdout | `stdout`/`file`/`tcp`/`ros2` |

ROS 2 下发为 `std_msgs/String`（JSON 文本）发布到 `/pick_target`，避免自定义消息编译依赖。

## 10. 边缘补偿标定（接相机后必做一次）

颜色掩膜与飞点剔除会让边缘系统性内缩，`edge_bias_px` 用来补偿。把天块本体放在实际工位高度：

```bash
python3 scripts/record_dataset.py --out datasets/calib
python3 tools/calibrate.py --data datasets/calib --truth 0.20
```

按输出把 `measure.edge_bias_px` 写回配置。地块也可用 `--truth 0.35` 复核。

## 11. 已知限制

- 只能测可见面。被遮挡到"看起来像 20cm"的物块判 `unknown`，不下发（保守，避免误抓地块）。
- 强反光/过曝会让 HSV 的 S 值塌陷导致候选丢失，需要漫射照明并重调阈值。
- 两个同色物块紧贴（间隙 < `cluster.eps_m`）会粘成一块，判 `unknown` 不下发；需调小 `eps_m`
  或降低 `voxel_m`，必要时按深度不连续切分。
- 顶面中心估计精度约 3~8mm（合成数据），实际受深度噪声影响；`edge_bias_px` 未标定时会有 ~5% 系统偏差。
- 抓取点假设物块水平放置、顶面完整可见；叠放场景依赖 `cluster.stacked_*` 参数，
  倾斜摆放或三层以上叠放尚未覆盖。
