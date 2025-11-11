#!/usr/bin/env python3
"""Test configurable reset ranges for position and orientation."""

import gymnasium as gym
import sym2real.envs
import numpy as np

class TestConfig:
    def __init__(self, env_type="drone", **ranges):
        if env_type == "drone":
            class EnvParams:
                wind_x, wind_y, wind_z = 0, 0, 0
                mass = 0.027
                com_x, com_y, com_z = 0.0, 0.0, 0.0
        else:
            class EnvParams:
                mass = 0.027
                wheel_friction = 0.6
                floor_friction = 0.4
        
        class Overrides:
            reference_type = 'hover'
        
        overrides = Overrides()
        for key, value in ranges.items():
            if value is not None:
                setattr(overrides, key, value)
        
        self.env_params = EnvParams()
        self.overrides = overrides

def test_reset_ranges():
    print("="*60)
    print("TESTING RESET RANGE CONFIGURATION")
    print("="*60)
    
    # Test drone with tight ranges
    print("\n--- Drone with tight position ranges ---")
    cfg = TestConfig("drone", 
                     reset_x_range=[-0.1, 0.1], 
                     reset_y_range=[-0.05, 0.05], 
                     reset_z_range=[0.95, 1.05])
    
    env = gym.make('CF2HoverMujocoEnvAttitudeRate-v0', cfg=cfg, render_mode='rgb_array')
    
    positions = []
    for i in range(5):
        obs, _ = env.reset(seed=42+i)
        positions.append(obs[:3])
        print(f"Reset {i+1}: Position = {obs[:3]}")
    
    positions = np.array(positions)
    print(f"Actual ranges: X[{positions[:,0].min():.3f}, {positions[:,0].max():.3f}], "
          f"Y[{positions[:,1].min():.3f}, {positions[:,1].max():.3f}], "
          f"Z[{positions[:,2].min():.3f}, {positions[:,2].max():.3f}]")
    env.close()
    
    # Test car with wide yaw range
    print("\n--- Car with wide yaw range ---") 
    cfg = TestConfig("car", reset_yaw_range=[-60.0, 60.0])
    
    env = gym.make('MushrCar-v0', cfg=cfg, render_mode='rgb_array')
    
    for i in range(3):
        obs, _ = env.reset(seed=100+i)
        print(f"Reset {i+1}: Position = {obs[:2]}")
    
    env.close()
    print("\n" + "="*60)

if __name__ == "__main__":
    test_reset_ranges() 