@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "%~dp0传感器波形查看器_UTC交付版_2026.11.25.2.exe" (
  start "" "%~dp0传感器波形查看器_UTC交付版_2026.11.25.2.exe"
) else if exist "%~dp0..\传感器波形查看器_UTC交付版.exe" (
  start "" "%~dp0..\传感器波形查看器_UTC交付版.exe"
) else (
  start "" "%~dp0dist\传感器波形查看器_UTC交付版.exe"
)
