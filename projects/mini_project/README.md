# Mini project: MCP-controlled 2-link arm

This demo shows an MCP client controlling a visible MuJoCo arm. The client does inverse kinematics locally, sends joint-angle targets to the model's position actuators through `mujoco_step`, and reads the resulting state from each response.

Open two terminals from the repository root.

Terminal 1:

```bash
./start.sh --transport streamable-http --port 8000 --viewer \
  --model projects/mini_project/mini_arm.xml
```

The server opens a MuJoCo window with the arm paused.

Terminal 2:

```bash
.venv/bin/python projects/mini_project/run_demo.py
```

The arm visits the red target markers and returns to the first marker. Every command and state response travels through the MCP endpoint at `http://127.0.0.1:8000/mcp`.

The server should remain paused while this demo uses deterministic `mujoco_step` calls. The script leaves the window and final state open after it finishes.
