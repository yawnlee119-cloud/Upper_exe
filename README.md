# 传感器波形查看器

双击本目录的 `传感器波形查看器_UTC交付版.exe`，选择接收器的 COM 口并连接。当前版本为 2026.12.08.2，串口固定为 2,000,000 baud、8N1。支持直流、交流和磁场显示、电脑 UTC 授时、磁场补帧和 CSV 导出。

使用 BLE_AUTO_new 时选择“交流 → 单路一对多波形（自动量程）→ 全部节点与通道”。模式 09 支持四个单路节点，每个节点采样率为 8 kHz。各路均为 ADC 0，可按节点号区分。CSV 中的 adc_raw 为折算码，减去 32768 得到居中值。[CSV 数据格式说明](串口上位机CSV数据格式说明.docx)

右上角的 Air780EGG 状态栏可查看网关的串口收帧、GNSS 授时和 MQTT 上传状态。

交流及直流四路模式下，在实时图选中曲线并点击“屏蔽选中通道”，波形、统计和波形 CSV 会排除该节点的该路 ADC。要恢复，在通道列表选中标有“已屏蔽”的通道，再点击“取消屏蔽”。

第二排“子模式”默认自动识别。使用旧单路直流板时，选择“直流” → “旧单路一对多（兼容）”可固定界面。直流单路和四路锁相模式均支持 DAC 扫描、设置、保存、按目标幅值统一设置及全部放电。

[操作与回放说明](源码/构建与回放.md) · [源码入口](源码/launch_utc.py) · [接收器固件](https://github.com/yawnlee119-cloud/Data_relay)

从源码运行，在 PowerShell 中执行以下命令。

```powershell
cd 源码
python -m pip install -r requirements.txt
python launch_utc.py
```

重新打包可在同一目录安装 PyInstaller 后执行 `python -m PyInstaller SensorWaveformViewer_UTC.spec`。
