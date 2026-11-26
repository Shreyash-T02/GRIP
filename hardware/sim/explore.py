import mujoco, numpy as np
P="assets/so_arm100/Simulation/SO101/so101_new_calib_camera.xml"
m=mujoco.MjModel.from_xml_path(P); d=mujoco.MjData(m)
print("nq",m.nq,"nu",m.nu,[m.joint(i).name for i in range(m.njnt)])
print("cams",[m.camera(i).name for i in range(m.ncam)], "sites",[m.site(i).name for i in range(m.nsite)])
for q in [np.zeros(6)]:
    d.qpos[:]=q; mujoco.mj_forward(m,d); s=m.site("gripperframe").id
    print("site pos",d.site_xpos[s].round(3)); print("site R\n",d.site_xmat[s].reshape(3,3).round(2))
    for b in ["gripper","moving_jaw_so101_v1","wrist_camera"]: print(b,d.xpos[m.body(b).id].round(3))
print([ (m.geom(i).name, m.geom_type[i]) for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i]][:40])
print("timestep",m.opt.timestep)
