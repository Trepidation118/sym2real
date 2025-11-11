import mujoco
import ctypes.util
import os

print("Python mujoco version:", mujoco.__version__)
lib_path = ctypes.util.find_library("mujoco")
print("Loaded libmujoco from:", lib_path or "not found")

print("MUJOCO_PY_MUJOCO_PATH:", os.environ.get("MUJOCO_PY_MUJOCO_PATH"))
print("LD_LIBRARY_PATH:", os.environ.get("LD_LIBRARY_PATH"))
