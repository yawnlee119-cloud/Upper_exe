# 七模式串口上位机

双击本目录的 `传感器波形查看器_UTC交付版.exe`，选择接收器的 COM 口并连接。当前版本为 2026.11.26.6，串口固定为 2,000,000 baud、8N1。支持直流、交流和磁场显示、电脑 UTC 授时、磁场补帧和 CSV 导出。

第二排“子模式”默认自动识别。使用旧单路直流板时，选择“直流” → “旧单路一对多（兼容）”可固定界面。直流单路和四路锁相模式均支持 DAC 扫描、设置、保存、按目标幅值统一设置及全部放电。

[操作与回放说明](源码/构建与回放.md) · [源码入口](源码/launch_utc.py) · [接收器固件](https://github.com/yawnlee119-cloud/Data_relay)

从源码运行，在 PowerShell 中执行以下命令。

```powershell
cd 源码
python -m pip install -r requirements.txt
python launch_utc.py
```

重新打包可在同一目录安装 PyInstaller 后执行 `python -m PyInstaller SensorWaveformViewer_UTC.spec`。
