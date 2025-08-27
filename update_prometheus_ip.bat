@echo off
cd /d %~dp0
echo [%date% %time%] Execution start >> update_ip.log
python update_ip.py >> update_ip.log 2>&1
echo [%date% %time%] Execution end >> update_ip.log
echo. >> update_ip.log
