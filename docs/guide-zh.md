# SmartCane 操作指南

1. 在 Cubie 上按[硬件指南](hardware.md)准备相机、IMU 与 native 驱动。使用 ToF 时按
   [VL53L8CX 指南](vl53l8cx.md)编译驱动。
2. 仓库默认配置使用夜间 NPU 模型、五路径选路和 5 FPS WebSocket 预览。按
   [启动指南](live-demo.md)在 Cubie 运行 `smartcane start`，在电脑用
   `smartcane connect --host <Cubie IP>` 看画面。
3. 想用浏览器就把 `preview.mode` 改为 `"web"`。改成 CPU 时把
   `inference.backend` 设为 `"cpu"`，启动时加 `--extra cpu`。

## 采集和回放

- `smartcane record recordings/新目录 --seconds 480` 在 Cubie 录制原始数据。
  传感器各自重连。需要的依赖和命令见[录制指南](recording.md)。
- `smartcane replay` 按原时间播放录制。可先开客户端，再开始回放。
- `smartcane render` 在本机导出视频或图片。两条命令和时间窗口示例见[启动指南](live-demo.md)。
- 更换相机或移动支架后，按[相机标定](../calibration/rgb_1280x720/README.md)和
  [联合标定](../calibration/camera_imu/README.md)重新采集和拟合。

BEV 灰色是未观测区域。ToF 缺测时，融合判断继续使用相机证据。杖尖抬起会改变
地面投影的高度假设，可能使平地回波被误判为下坎。
