@echo off
rem Driving game on the CPU (plain MuJoCo, simenv.CpuSimEnv): runs next to a GPU training.
rem MSVC environment for torch.compile of the car model (3 ms instead of 120 ms per step); English / UTF-8 output,
rem the German cl.exe banner broke inductor's cp1252 decode.
rem   myo_core\supermimic\game\game_cpu.bat [policy.pt] [shift_teacher.pt]   then open http://localhost:8790/game/
call "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set VSLANG=1033
chcp 65001 >nul
set PYTHONUTF8=1
set CUDA_VISIBLE_DEVICES=
cd /d %~dp0\..\..\..
set HL=%1
if "%HL%"=="" set HL=logs/supermimic/hl_rl_v12_local/last.pt
set SH=
if not "%2"=="" set SH=--shift %2
.venv\Scripts\python.exe -m myo_core.supermimic.hl_game --dev cpu --hl %HL% %SH%
