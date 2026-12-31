from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cofly_l2_17_complementary_view.controller import (
    FlightDisplay, build_complementary_schedule, command_drones, simulate_reference_trajectory, spawn_container_trucks,
)
