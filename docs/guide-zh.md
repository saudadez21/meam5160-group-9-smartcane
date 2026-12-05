# Smart Cane 操作指南（中文）

这份指南讲怎么在 Radxa Cubie A7S 上运行整套智能盲杖、怎么读输出、出问题怎么办。
英文的分项文档在 `docs/` 和 `calibration/` 里，这里会给出链接。

> **在 VS Code 里看**：按 `Cmd + Shift + V` 打开预览，表格和标题会正常显示。

---

## 1. 系统在做什么

```
摄像头 ──► NPU 分割（可走 / 马路 / 障碍）──► 俯视网格 ──► 左 / 中 / 右 打分 ─┐
IMU（BNO085）──► 每帧的相机俯仰、高度 ─────────┘                          ├──► 决策 ──► 终端 / 网页 / 日志
ToF（VL53L8CX 8×8）──► 地面坐标 ──► 障碍 / 台阶 / 下坡 ──► 否决某条路线 ──┘
```

- **摄像头选路**：分割结果压成俯视网格，算出左、中、右三条路线里"可走"的比例。
- **IMU 定姿态**：按时间戳取每一帧对应的 IMU 姿态，算出相机此刻往下看多少度、离地多高（假设杖尖着地）。
- **ToF 能否决**：竖着的东西（人、椅子、台阶）摄像头在俯视图里看不准，ToF 直接量距离。
  ToF 说某条路线有危险，这条路线就不能走，不管摄像头怎么说。

决策一共五种：`go straight`、`go left`、`go right`、`stop`、`unknown`（姿态不可用，比如相机朝天）。

---

## 2. 硬件和接线

主控是 Cubie A7S 的 30-pin 排针（物理 Pin 编号）。

| 设备 | 接口 | 引脚 |
|---|---|---|
| USB 摄像头 | USB | `/dev/video0`，1280×720 |
| BNO085 IMU | SPI1 | MOSI 19、MISO 21、CLK 23、CS 24、INT 16、RST 18、WAKE 22、P1 → 3.3V（17） |
| VL53L8CX ToF（Pololu #3419） | I2C7，地址 0x29 | SDA 3、SCL 5、LP 13、INT 15、`SPI/I2C` 接 GND |
| 供电 | | 3.3V（Pin 1）给 IMU 和 ToF，GND（Pin 6） |

> ⚠️ **ToF 很怕掉电**（见第 9 节）。线尽量短（Pololu 建议小于 8 cm）。

---

## 3. 一次性准备

### 3.1 Mac：拿到代码

```sh
cd "/Users/justinjiang/Desktop/MEAM 5160"
git clone git@github.com:saudadez21/meam5160-group-9-smartcane.git
```

用 **SSH 地址**（`git@github.com:...`）推送不用输密码。已经用 HTTPS 克隆的，改一下：

```sh
git remote set-url origin git@github.com:saudadez21/meam5160-group-9-smartcane.git
```

> GitHub 从 2021 年起不接受账号密码推送。看到 `Password for 'https://...'` 时按 `Ctrl + C`，改用 SSH。
> 推不上去（`Permission denied`）：让仓库主人在 **Settings → Collaborators** 里加你。

### 3.2 Mac：免密 SSH 进板子

`~/.ssh/config` 里已经有：

```text
Host Radxa_MEAM_5160
    HostName 10.103.204.125
    User radxa
```

第一次要把 Mac 的钥匙放到板子上（输一次板子密码）：

```sh
ssh-copy-id Radxa_MEAM_5160
```

板子换了网络、IP 变了，就改 `HostName`。在板子上用 `hostname -I` 查 IP。

### 3.3 板子：依赖和驱动

都在仓库根目录 `~/meam5160-group-9-smartcane` 里做。

| 东西 | 怎么准备 | 详细文档 |
|---|---|---|
| Python 环境 | `uv run --locked ...` 会自动装 | `pyproject.toml` |
| NPU 库 | `third_party/viplite/` 放 SDK 文件，再编译 `smartcane-viplite.so` | `README.md` 的 NPU 一节 |
| ToF 驱动 | `third_party/vl53l8cx/` 放 ST 的 STSW-IMG040，再 `make -C src/smartcane/sensors/vl53l8cx/native` | [vl53l8cx.md](vl53l8cx.md) |
| 相机内参、相机-IMU 标定 | 已经在仓库里（`results/calibration/`） | [camera_imu/README.md](../calibration/camera_imu/README.md) |

---

## 4. 日常启动

CPU 和 NPU 分别读取 [live_cpu.toml](../config/live_cpu.toml) 和
[live_npu.toml](../config/live_npu.toml)。可以用 `--config FILE` 加载自己的
TOML，覆盖默认设置。命令行参数优先，例如 `--no-tof` 可以临时关闭 ToF。
TOML 里模型、库、标定文件和日志的相对路径都从仓库根目录计算。

### 4.1 启动脚本（推荐）

在板子上存一个脚本，以后只打一个短命令，不怕长命令粘贴出错。整段一次粘贴：

```sh
cat > ~/run_npu_tof.sh <<'EOF'
#!/bin/bash
cd ~/meam5160-group-9-smartcane || exit 1
VIPLITE_DIR="$PWD/third_party/viplite"
export LD_LIBRARY_PATH="$VIPLITE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec uv run --locked --extra imu python scripts/cane_live_npu.py \
  --library "$VIPLITE_DIR/smartcane-viplite.so" \
  --camera /dev/video0 --view 8080 --tof \
  --log "/tmp/npu_tof_$(date +%H%M%S).csv" "$@"
EOF
chmod +x ~/run_npu_tof.sh
```

以后启动：

```sh
~/run_npu_tof.sh
```

后面还可以加参数，比如 `~/run_npu_tof.sh --bev-image`。
NPU 默认加载夜间模型。要选日间模型，加 `--model models/cane_ppliteseg_640x352_pcq_a733.nb`。

### 4.2 完整命令

**NPU 版本**（推荐：每帧约 85 ms，CPU 负载小，ToF 不容易掉电）：

```sh
cd ~/meam5160-group-9-smartcane
VIPLITE_DIR="$PWD/third_party/viplite"
LD_LIBRARY_PATH="$VIPLITE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  uv run --locked --extra imu python scripts/cane_live_npu.py \
  --library "$VIPLITE_DIR/smartcane-viplite.so" \
  --camera /dev/video0 --view 8080 --tof --log "/tmp/npu_tof_$(date +%H%M%S).csv"
```

**CPU 版本**（备用：每帧约 660–960 ms，8 核满载，**容易导致 ToF 掉电**）：

```sh
cd ~/meam5160-group-9-smartcane && uv run --locked --extra cpu --extra imu python scripts/cane_live_cpu.py --camera /dev/video0 --threads 4 --view 8080 --tof --log /tmp/cpu_tof_$(date +%H%M%S).csv
```

停止：在终端按 `Ctrl + C`。

### 4.3 参数

| 参数 | 作用 | 默认 |
|---|---|---|
| `--camera` | 摄像头 | `0`（`/dev/video0`） |
| `--view PORT` | 开网页预览 | 不开 |
| `--tof` | 读 ToF，**参与决策**（否决路线），网页上也显示 | 不开 |
| `--tof-bus` | ToF 的 I2C 设备 | `/dev/i2c-7` |
| `--bev-image` | 俯视图显示**真实画面**（贴胶带验证距离用），不显示分割颜色 | 关 |
| `--policy` | `lanes`：左中右三条道；`waypoint`：5 条候选路线（见第 5 节） | `lanes` |
| `--threshold` | 一条路线"可走"所需的比例（`lanes` 策略） | `0.5` |
| `--log FILE` | 每帧写一行 CSV。**文件不能已存在** | 不写 |
| `--serial DEVICE` | 每帧把决策发一行到串口（见 4.4） | 不发 |
| `--baud` | 串口波特率（9600 / 19200 / 38400 / 57600 / 115200） | `115200` |
| `--speak` | 把决策用语音播出来（见 4.5） | 不播 |
| `--seconds N` | 跑 N 秒后自动停 | `0`（一直跑） |
| `--threads N` | 仅 CPU 版：ONNX Runtime 线程数 | `4` |
| `--spi-device` / `--int-line` / `--rst-line` / `--wake-line` | IMU 接线 | PCB V2 的默认值 |

### 4.4 串口输出（`--serial`）

每处理一帧，就往串口发一行纯文本（8N1，行尾 `\r\n`）：

```text
00214,stop,L0.13,C0.84,R0.55,ToF obstacle 1.30 m/obstacle 0.46 m/step 0.98 m
```

逗号隔开的依次是：帧号、决策、左中右分数（`-` 表示没有），最后是 ToF 结果（只有加了 `--tof` 才有；ToF 掉线时是 `ToF none`）。
串口那头没人读、缓冲区满了时，这一行直接丢掉，不会卡住主程序。

**先在自己的 SSH 终端里看效果**（`/dev/tty` 就是当前终端，不用接任何线）：

```sh
~/run_npu_tof.sh --serial /dev/tty
```

**接到电脑或别的单片机**：用 USB 转 TTL 线（3.3V 电平），TX 接对方 RX、GND 接 GND。

| 串口 | 怎么用 |
|---|---|
| `/dev/ttyUSB0` / `/dev/ttyACM0` | 板子 USB 口接 USB 转串口线或单片机，最简单 |
| `/dev/ttyAS0`（UART0） | 是系统调试控制台，会混进开机日志和登录提示，不推荐 |
| UART2/3/4 | 默认关着（`/boot/dtbo/*uart*.dtbo.disabled`），要开 overlay 并重启 |

串口设备属于 `dialout` 组，radxa 用户第一次要加进去（需要密码，重新登录后生效）：

```sh
sudo usermod -aG dialout radxa
```

电脑那头用串口监视器（Arduino IDE、`screen /dev/tty.usbserial-xxx 115200`）就能看到决策。

### 4.5 语音播报（`--speak`）

加上 `--speak`，程序会把决策**说出来**，从默认音频输出播放，比如蓝牙 AirPods。用的是 `espeak-ng`，在后台播放，不会拖慢每帧的处理。

| 规则 | 说明 |
|---|---|
| 决策稳定 3 帧才播 | 来回跳的决策不播 |
| 跟上一次播的不一样才播 | 一直直行不会一直说 "Straight" |
| `stop` 持续时每 4 秒提醒一次 | 并且会打断正在说的话 |
| 开了 `--tof` 时，正前方有危险会带上距离 | 例如 "Stop. Obstacle, 0.5 meters" |
| `unknown` 不播 | 避免误报 |

**一次性准备（每块板子只做一次）**

1. 装语音合成：`sudo apt install -y espeak-ng`
2. 让 radxa 用户能用蓝牙音频。板子开机会进 HDMI 登录界面（sddm），PipeWire 默认只把蓝牙音频给"坐在屏幕前"的那个会话，SSH 登录的 radxa 用户拿不到：

   ```sh
   mkdir -p ~/.config/wireplumber/wireplumber.conf.d
   printf 'wireplumber.profiles = {\n  main = {\n    monitor.bluez.seat-monitoring = disabled\n  }\n}\n' \
     > ~/.config/wireplumber/wireplumber.conf.d/80-bluez-no-seat.conf
   systemctl --user restart wireplumber
   ```

3. 配对耳机：AirPods 放在充电盒里、打开盖子，长按盒子背面的按钮直到**白灯闪烁**；附近手机、电脑的蓝牙先关掉，否则它会连回去。然后运行：

   ```sh
   scripts/pair_airpods.sh AA:BB:CC:DD:EE:FF
   ```

   耳机地址用 `bluetoothctl --timeout 30 scan on` 和 `bluetoothctl devices` 查。脚本会一直扫描，等耳机出现了再配对、信任、连接。
   我们组的耳机（Ptrz AirPods）已经配好了，地址是 `38:EC:0D:C8:F8:AB`，这一步不用再做。

**每次开机**

登录界面每次开机都会启动并占住蓝牙音频，所以要先关掉它，再连耳机、启动程序：

```sh
sudo systemctl stop sddm
scripts/connect_airpods.sh
~/run_npu_tof.sh --policy waypoint --speak
```

`connect_airpods.sh` 会自动重试连接、把耳机设成默认输出，最后说一句 "AirPods connected"。换耳机的话把地址作为参数传进去。
想彻底省掉第一步，可以永久关掉登录界面：`sudo systemctl disable --now sddm`。要恢复就运行 `sudo systemctl enable --now sddm`。

| 问题 | 怎么办 |
|---|---|
| 脚本说 sddm 正在运行 | 先运行 `sudo systemctl stop sddm` |
| 连不上（`page-timeout`） | 把耳机从盒子里拿出来；手机、Mac 的蓝牙关掉；再运行一次 |
| 蓝牙连上了但没声音 | `systemctl --user restart wireplumber`，再运行一次脚本 |
| AirPods 放回盒子 | 会断开，拿出来后重新运行 `scripts/connect_airpods.sh` |

---

## 5. 网页预览

启动后终端会打印类似这样的行：

```text
Open http://10.103.204.125:8080/
```

浏览器直接打开 `http://板子IP:8080/` 就行，网址固定不变，可以存成书签。
（相机标定页会往板子上存图片，那个页面的网址仍带一串随机字符，要复制终端打印的整行。）

页面上有：

- **左边**：摄像头画面 + 分割颜色（绿 可走、紫 马路、红 障碍）
- **右边**：俯视网格，0.5–2.5 m 的距离线，黄线是正前方
  - 开了 `--tof` 时还有彩色圆点：**灰** 地面、**橙** 台阶、**红** 障碍、**蓝** 下坡
- **下方**：决策、俯仰、横滚、高度、推理时间、L/C/R 分数、8×8 ToF 距离表
- **加了 `--policy waypoint` 时**：俯视图上画出 5 条候选路线（L2 左大弯、L1 左小弯、S 直行、R1 右小弯、R2 右大弯），下方有路线表

  | 线型 | 含义 |
  |---|---|
  | 粗绿线 | 被选中的路线 |
  | 浅绿线 | 可走长度够（≥ 0.8 m） |
  | 黄线 | 能走但太短 |
  | 灰色虚线 | 没观测到可走的地面 |
  | 红色 ✕ | 在这里被挡住 |

  路线表每行是一条路线：可走长度、结束原因（`Clear to 2 m` 走到头、`Blocked` 被挡、`Out of view` 看不到），被选中的那行高亮。

---

## 6. 终端输出怎么读

```text
0214 | infer 83 ms | age 128 ms | IMU 9.1 ms | pitch +20.3 deg roll -4.2 deg h 0.62 m | L/C/R 0.13 / 0.84 / 0.55 | ToF obstacle 1.30 m / obstacle 0.46 m / step 0.98 m (4 fr) | stop
```

| 字段 | 意思 |
|---|---|
| `0214` | 帧号 |
| `infer 83 ms` | 模型推理时间 |
| `age 128 ms` | 这一帧从拍下到处理完用了多久 |
| `IMU 9.1 ms` | 离这一帧最近的 IMU 读数差了多久 |
| `pitch / roll / h` | 相机往下看的角度、左右歪的角度、离地高度 |
| `L/C/R 0.13 / 0.84 / 0.55` | **摄像头**：左、中、右路线里可走的比例 |
| `ToF ... (4 fr)` | **ToF**：每条路线是 `clear` 还是 `obstacle / step / drop` 加最近距离；用了 4 帧 ToF 确认 |
| `ToF none` | 这一帧附近没有可用的 ToF 数据（ToF 掉线或在重连）→ 只用摄像头 |
| `stop` | 最终决策 |
| `BEV unknown: ...` | 没法做俯视图，后面是原因（比如相机朝上、IMU 没对上） |

上面这行的意思：摄像头说中间 84% 能走，但 ToF 看到**中间 0.46 m 有障碍**，否决了中间；左右也走不了 → `stop`。

---

## 7. ToF 否决规则

代码在 `src/smartcane/vision/tof_hazards.py`，规则来自 PDR 第 5 页。

**每个 ToF 帧（10 Hz）**：用这一帧自己时间戳对应的 IMU 姿态，把 64 个点换算成地面坐标（x 右、y 前、z 高度），再分类（y 是往前的距离，单位 m）：

| 类别 | 条件 |
|---|---|
| 地面 | \|z\| < 0.05 + 0.04·y |
| **下坡（drop）** | z < −(0.10 + 0.04·y) |
| **台阶（step）** | 0.10 ≤ z < 0.30，且高于地面容差 |
| **障碍（obstacle）** | z ≥ 0.30 |
| 不确定 | 介于以上之间，不算危险 |

**路线**：左 −0.75 ~ −0.25 m、中 −0.25 ~ 0.25 m、右 0.25 ~ 0.75 m，只看前方 0.2–1.5 m。
一条路线里**至少 2 个可靠的点**是同一类危险，才算这一帧有危险；多类危险时取最严重的（下坡 > 障碍 > 台阶）。

**多帧确认**：取摄像头这一帧前后 0.3 s 内的 ToF 帧，**至少 2 帧**都报才算数（只有 1 帧时就看这 1 帧）。

**决策**：

- 路线能走 = 摄像头比例 ≥ `--threshold` **且** ToF 没报危险
- 中间能走 → `go straight`；否则左右挑能走的（都能走挑分数高的）；都不能走 → `stop`
- **正前方是下坡 → 一律 `stop`**
- 没有 ToF 数据时，和不加 `--tof` 一样，只看摄像头

可以改的数字都在文件顶部：`HAZARD_RANGE_M`、`MIN_ZONES`、`MIN_FRAMES`、`FRAME_WINDOW_NS`、`LANES`。
阈值是 PDR 的初始值，**要实测后再调**。

---

## 8. 日志（`--log`）

每帧一行 CSV，方便事后分析。主要的列：

| 列 | 意思 |
|---|---|
| `frame_host_ns` | 这一帧的时间戳 |
| `imu_nearest_ms`、`imu_gap_ms` | IMU 对齐情况 |
| `pitch_deg`、`roll_deg`、`height_m` | 相机姿态 |
| `visible_fraction` | 俯视网格里看得到的比例 |
| `left`、`center`、`right` | 摄像头的路线分数 |
| `tof_frames` | 用了几帧 ToF（没开 `--tof` 时为空） |
| `tof_left`、`tof_center`、`tof_right` | 每条路线的 ToF 结果，如 `obstacle 0.46 m` |
| `decision` | 决策 |
| `pose_status` | `matched`，或者为什么没法做俯视图 |
| `infer_ms`、`frame_age_ms` | 速度 |

拿到 Mac 上：

```sh
scp Radxa_MEAM_5160:/tmp/npu_tof_*.csv .
```

---

## 9. 故障排除

### 9.1 常见问题

| 现象 | 原因 | 解决 |
|---|---|---|
| 浏览器 **404 Not Found** | 标定页的网址少了随机后缀 | 复制终端里打印的整行 `Open http://...` |
| 浏览器打不开 | Mac 和板子不在同一个网络，或 IP 变了 | 板子上 `hostname -I` 查 IP |
| `[Errno 17] File exists: '/tmp/...csv'` | `--log` 不会覆盖旧文件 | 换个文件名，或用 `$(date +%H%M%S)` |
| 命令前后出现 `^[[200~` | 终端粘贴模式乱了（常在程序异常退出后） | 先运行 `reset` 再粘贴；还不行就 `bind 'set enable-bracketed-paste off'` |
| `Camera height is too low` | 杖尖没着地 / 姿态不对 | 杖尖着地，相机往下 20–40° 最好 |
| `Camera is level or angled upward` | 相机朝上 | 手杖握斜一点 |
| 摄像头打不开 | 另一个程序占着摄像头 | 先停掉其他程序（见 9.4） |
| `uv: command not found` | 不在板子上，或 uv 没装 | 在板子上运行 |

### 9.2 ToF 掉线

网页显示 `ToF unavailable ... (reconnecting, attempt N)`，或终端显示 `ToF none`。

- **程序会自动重连**：出错或 2 秒没数据时，每 1 秒重新初始化一次。期间**决策只用摄像头**。
- N 不停增加、一直连不上 → 多半是 **ToF 卡死**（见 9.3）。

**单独测试 ToF**（先停掉主程序）：

```sh
cd ~/meam5160-group-9-smartcane && uv run --locked python -u scripts/read_vl53l8cx.py --bus /dev/i2c-7 --hz 10 --frames 3000 2>&1 | grep --line-buffered -E "Frame [0-9]+ \||timeout|fail|rror|Received"
```

正常时每 0.1 s 一行 `Frame N | stream ...`。出现 `timeout` 或报错退出就是有问题。

### 9.3 ToF 卡死（`is_alive ... ST status=255`，一直重连失败）

**原因**：负载大（尤其 CPU 版 8 核满载）时供电被拉低，ToF 在通信途中掉电。芯片内部处理器卡死，
有时还把 I2C 数据线一直拉低，整条 I2C7 总线不能用。**软件救不回来，必须给 ToF 断一次电。**

**恢复**（任选一个）：

1. **只拔 ToF 的 VIN 线**，等 3 秒，插回去。程序不用停，几秒后会自动重连上。（小心别碰到旁边的针脚）
2. 整个板子**拔电源**，等 10 秒再插上。

> `sudo reboot` 没用：软重启时排针上的 3.3V 不会断。
> 试过拉 LP 引脚、复位 I2C 控制器（`echo 2517000.twi | sudo tee .../unbind` 再 `bind`），都救不回卡死的芯片。

**预防**：

| 做法 | 效果 |
|---|---|
| **用 NPU 版本** | CPU 负载小很多，最有效 |
| ToF 的 VIN–GND 之间**加电容**（10–47 µF + 0.1 µF，靠近 ToF） | 吃掉激光脉冲时的瞬间电流 |
| 更好的电源（PD 充电宝 / 5V 3A 适配器） | 充电宝电流不够也会掉电 |
| ToF 改用 5V 供电 | **先确认** Pololu #3419 的 VIN 允许 5V |
| 线短、焊牢 | 减少接触不良 |
| （以后）MOSFET 控制 ToF 电源 | 软件发现卡死时能自动断电重启 |

**判断是不是供电问题**（开两个终端）：终端 1 单独跑 ToF（9.2 的命令），终端 2 启动主程序**不带 `--tof`**。
终端 2 一启动终端 1 就掉线 → 就是负载导致的供电问题。

### 9.4 查看 / 关掉板子上的程序

```sh
ps -eo pid,etime,pcpu,cmd | grep -E "cane_live|read_vl53" | grep -v grep
```

```sh
kill <PID>
```

> 不要用 `pkill -f cane_live` 写在同一行别的命令里：它会把这条命令自己也匹配上。

### 9.5 IMU 读不到

先确认 SPI 设备在：

```sh
ls -l /dev/spidev1.0
```

再启动主程序（第 4 节），**不加 `--tof`**。终端里 `IMU x ms` 有数、`pitch` 跟着手杖动，就说明 IMU 正常。
一直是 `BEV unknown: ...` 或启动就报 IMU 错误，就查接线。

之前 IMU 没反应都是**接线松了**：复位后 INT 一直是高电平、SPI 读出全是 `ff`。检查 VIN、P1（必须接 3.3V）、RST、MISO。

---

## 10. 验证距离准不准（贴胶带）

1. 地上手杖正前方每隔 0.5 m 贴一条胶带
2. 启动时加 `--bev-image`，俯视图显示真实画面
3. 手杖**正对**胶带（胶带在俯视图里是横的），换几种握法看胶带是否落在对应的距离线上

我们测过：0.5 m 间距误差 **≤ 4 cm**。注意俯视图的 0 m 是"相机正下方"，不是杖尖。

---

## 11. 开发流程

```sh
git checkout -b feat/xxx            # 新功能开新分支
# ... 改代码 ...
PYTHONPATH=src:scripts python -m unittest discover -s tests   # 跑测试
uv run ruff format . && uv run ruff check .                    # 格式和检查
git add ... && git commit -m "feat(...): ..." && git push -u origin feat/xxx
```

然后在 GitHub 上开 Pull Request 合到 `main`，让队友看过再合并。

板子上更新代码：

```sh
cd ~/meam5160-group-9-smartcane && git status && git fetch origin && git checkout <分支> && git pull
```

`git status` 有没提交的改动时，先问清楚是谁改的，别弄丢。

---

## 12. 还没做的

| 事情 | 说明 |
|---|---|
| ToF 阈值实测调整 | 30 cm 障碍、2 个点、2 帧都是初始值；先在**空地**上确认三条路线都是 `clear`（不误报） |
| ToF 和相机的角度标定 | 程序假设 ToF 和相机朝向平行；空地上也报 step/obstacle 就要标定 |
| 多帧平滑 | 避免决策在两个结果之间来回跳 |
| 摆杖补偿 | 用 IMU 的偏航角把左中右修正回行走方向 |
| 户外 / 新路线实测 | 用 `scripts/cane_record.py` 录数据做离线评估 |
