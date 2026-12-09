# Driving a car manually in CARLA

Useful for getting a feel for a town or for CARLA's vehicle physics. Open two PowerShell
windows. `$env:CARLA_ROOT` is your CARLA 0.9.16 install folder.

## Default CARLA physics

**Window 1: start CARLA**

```powershell
& "$env:CARLA_ROOT\CarlaUE4.exe"
```

**Window 2: once CARLA has loaded, start manual driving** (from the repo root, with the venv active)

```powershell
python "$env:CARLA_ROOT\PythonAPI\examples\manual_control.py" --filter vehicle.tesla.model3
```

## Chrono physics

Start CARLA with Chrono enabled:

```powershell
& "$env:CARLA_ROOT\CarlaUE4.exe" --chrono
```

Then run:

```powershell
python "$env:CARLA_ROOT\PythonAPI\examples\manual_control_chrono.py" --filter vehicle.tesla.model3
```

Click the Pygame window. Use `W`/`S` for throttle/brake, `A`/`D` to steer, and `Ctrl+O` to
toggle Chrono/default physics. Press `Esc` to close the manual client cleanly, then close CARLA.

The stock `manual_control_chrono.py` only prints `o pressed` on `Ctrl+O`, which does not say
which physics is now active: count your presses (odd = Chrono, even = default).

Chrono is for exploration only. All results in this project use CARLA's default physics
(decided in Week 4 after `exp24`/`exp25` showed a Chrono car does not hold still under full
brake in CARLA 0.9.16).
