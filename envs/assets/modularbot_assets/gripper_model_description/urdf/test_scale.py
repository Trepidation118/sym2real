import mujoco
import mujoco.viewer

mjcf = '''
<mujoco model="scale_test">
  <asset>
    <mesh name="box" file="../meshes/base_link.stl" scale="0.001 0.001 0.001"/>
  </asset>
  <worldbody>
    <body name="body1" pos="0 0 0">
      <geom type="mesh" mesh="box"/>
    </body>
  </worldbody>
</mujoco>
'''

with open("test_model.xml", "w") as f:
    f.write(mjcf)

model = mujoco.MjModel.from_xml_path("test_model.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
