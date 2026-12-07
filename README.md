# Akshi-3

Akshi-3 explores software for indoor drone navigation without GPS. The first milestone simulates a robot moving in a horizontal plane. The Python robot pose uses x and y in metres and heading in degrees, with zero pointing along +x and positive turns counterclockwise. The Robot class provides separate forward moves and turns. LiDAR scan angles are in world-frame degrees. The model assumes perfect motion and omits altitude and flight dynamics.

## Run on Windows

Open the Akshi-3 folder in VS Code with the Python and Jupyter extensions. Open `notebooks/01_robot_motion.ipynb`, choose the **Akshi-3 (.venv)** kernel if listed or select the projectâ€™s `.venv` under **Python Environments**, then click **Run All**. Try changing the speed and yaw rate in the plotting cell.

The Python module is in `src/robot_motion.py`. From the project root, run the tests in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Recreate the environment

Use Python 3.14 on Windows. Run from the project root.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name akshi-3 --display-name "Akshi-3 (.venv)"
```

## Ubuntu and WSL 2

1. In PowerShell, use `wsl --list --verbose` and `wsl --version` to check the Ubuntu distribution and WSLg. In Ubuntu, run `cat /etc/os-release` and verify that a Linux GUI app opens before installing Gazebo. [Microsoft WSL commands](https://learn.microsoft.com/en-us/windows/wsl/basic-commands)
2. The PX4 guide pairs Ubuntu 24.04 with ROS 2 Jazzy and Gazebo Harmonic. Confirm the combination against the PX4 release you choose. Keep the Linux workspace under your Ubuntu home directory and create a separate Linux environment. [PX4 on WSL 2](https://docs.px4.io/main/en/dev_setup/dev_env_windows_wsl) Â· [PX4 ROS 2 setup](https://docs.px4.io/main/en/ros2/user_guide)
3. Verify ROS 2 with a publisher and subscriber, then verify Gazebo opens a sample world. When those checks pass, try the PX4 software-in-the-loop simulator. [PX4 Gazebo guide](https://docs.px4.io/main/en/sim_gazebo_gz/)
