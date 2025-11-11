import time

import mujoco
import mujoco.viewer
from scipy.spatial.transform import Rotation as R

# load the model

xml = "/home/el183/sym2real/envs/assets/drift_mushr_car/one_car.xml"
# xml = "/home/el183/sym2real/envs/assets/bitcraze_crazyflie_2/scene.xml"

m = mujoco.MjModel.from_xml_path(xml)
d = mujoco.MjData(m)

with mujoco.viewer.launch_passive(m, d) as viewer:
  # Close the viewer automatically after 30 wall-seconds.
  start = time.time()
  while viewer.is_running() and time.time() - start < 300:
    step_start = time.time()
    
    # apply action
    mujoco.mj_step(m, d)
    viewer.sync()

    # Rudimentary time keeping, will drift relative to wall clock.
    time_until_next_step = m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)