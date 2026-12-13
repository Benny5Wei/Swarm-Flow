# Isolated Blocks AirSim for Swarm-Formation Gate C

This directory launches a second AirSim process and never reuses the collection
process on `127.0.0.1:41461`.

- isolated project: `Cosys-AirSim/Unreal/Environments/Blocks/Blocks.uproject`
- isolated RPC: `127.0.0.1:41471`
- map: `/Game/FlyingCPP/Maps/FlyingExampleMap`
- vehicles: `ShadowDrone1`, `ShadowDrone2`, `ShadowDrone3`
- LiDAR on every vehicle: `ShadowLidar`
- AirSim global geodetic origin: `(47.641468, -122.140165, 122.0)`
- planning common NED origin: Blocks PlayerStart / configured `ShadowDrone2` spawn

Cosys-AirSim reports multirotor kinematics in a vehicle-local NED frame. The
three configured spawn offsets are therefore added by `host_reader.py`:

```text
ShadowDrone1: (north=0, east=-3, down=0) m
ShadowDrone2: (north=0, east= 0, down=0) m
ShadowDrone3: (north=0, east= 3, down=0) m
```

The Cosys-AirSim CPU LiDAR returns points in sensor-local NED; its API pose is
the sensor pose in vehicle-local NED. `host_reader.py` performs:

```text
sensor-local NED -> vehicle-local NED -> common map NED -> ROS world ENU
```

Commands:

```bash
cd $SWARM_FLOW_ROOT/swarmcv
./expert/swarm_formation/isolated_airsim/launch.sh
./expert/swarm_formation/isolated_airsim/verify_host_reader.sh
./expert/swarm_formation/isolated_airsim/stop.sh
```

`probe_read_only.py` and `host_reader.py` do not enable API control, arm, move,
pause, reset, or write simulator state. The process is intentionally left
running after verification so subsequent Gate-C work can reuse it; use only the
PID-guarded `stop.sh` when it should be stopped.
