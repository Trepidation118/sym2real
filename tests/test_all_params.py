#!/usr/bin/env python3
"""
Test script to verify that mass, wind, and center of mass configurations actually affect drone dynamics.
"""

import gymnasium as gym
import sym2real.envs
import numpy as np


class TestConfig:
    """Config class to test different parameter effects."""
    
    def __init__(self, mass=0.027, wind_x=0.0, wind_y=0.0, wind_z=0.0, com_x=0.0, com_y=0.0, com_z=0.0):
        class EnvParams:
            pass
        
        class Overrides:
            reference_type = 'hover'
        
        # Set parameters
        env_params = EnvParams()
        env_params.mass = mass
        env_params.wind_x = wind_x
        env_params.wind_y = wind_y
        env_params.wind_z = wind_z
        env_params.com_x = com_x
        env_params.com_y = com_y
        env_params.com_z = com_z
        
        self.env_params = env_params
        self.overrides = Overrides()


def test_parameter_effects():
    """Test if changing mass, wind, and COM has visible effects on drone dynamics."""
    
    print("="*80)
    print("TESTING MASS, WIND, AND CENTER OF MASS CONFIGURATION EFFECTS")
    print("="*80)
    
    # Test configurations
    configs = [
        ("Baseline (mass=0.027, no wind, COM=0)", TestConfig(mass=0.027, wind_x=0, wind_y=0, wind_z=0, com_x=0, com_y=0, com_z=0)),
        ("Heavy drone (mass=0.050)", TestConfig(mass=0.050, wind_x=0, wind_y=0, wind_z=0, com_x=0, com_y=0, com_z=0)),
        ("Light drone (mass=0.015)", TestConfig(mass=0.015, wind_x=0, wind_y=0, wind_z=0, com_x=0, com_y=0, com_z=0)),
        ("Wind X=2 m/s", TestConfig(mass=0.027, wind_x=2.0, wind_y=0, wind_z=0, com_x=0, com_y=0, com_z=0)),
        ("Wind Y=2 m/s", TestConfig(mass=0.027, wind_x=0, wind_y=2.0, wind_z=0, com_x=0, com_y=0, com_z=0)),
        ("Wind Z=-1 m/s (downward)", TestConfig(mass=0.027, wind_x=0, wind_y=0, wind_z=-1.0, com_x=0, com_y=0, com_z=0)),
        ("COM X offset = 0.01", TestConfig(mass=0.027, wind_x=0, wind_y=0, wind_z=0, com_x=0.01, com_y=0, com_z=0)),
        ("COM Y offset = 0.01", TestConfig(mass=0.027, wind_x=0, wind_y=0, wind_z=0, com_x=0, com_y=0.01, com_z=0)),
        ("COM Z offset = 0.01", TestConfig(mass=0.027, wind_x=0, wind_y=0, wind_z=0, com_x=0, com_y=0, com_z=0.01)),
    ]
    
    action = [0.5, 0.1, 0.0, 0.0]  # Small thrust + roll torque
    num_steps = 15
    
    results = []
    
    for name, cfg in configs:
        print(f"\n--- {name} ---")
        
        env = gym.make('CF2HoverMujocoEnvAttitudeRate-v0', cfg=cfg, render_mode='rgb_array')
        obs, _ = env.reset(seed=42)  # Fixed seed for consistency
        
        print(f"Config: mass={cfg.env_params.mass}, wind=[{cfg.env_params.wind_x}, {cfg.env_params.wind_y}, {cfg.env_params.wind_z}], COM=[{cfg.env_params.com_x}, {cfg.env_params.com_y}, {cfg.env_params.com_z}]")
        print(f"Initial - Position: {obs[:3]}, Velocity: {obs[7:10]}")
        
        positions = [obs[:3].copy()]
        velocities = [obs[7:10].copy()]
        
        # Take several steps with the same action
        for step in range(num_steps):
            obs, reward, terminated, truncated, info = env.step(action)
            positions.append(obs[:3].copy())
            velocities.append(obs[7:10].copy())
            
            if step < 2:  # Print first few steps
                print(f"Step {step+1:2d} - Position: {obs[:3]}, Velocity: {obs[7:10]}")
        
        final_pos = positions[-1]
        final_vel = velocities[-1]
        
        # Calculate trajectory metrics
        pos_change = final_pos - positions[0]
        vel_change = final_vel - velocities[0]
        
        print(f"Final - Position: {final_pos}, Velocity: {final_vel}")
        print(f"Total change - Position: {pos_change}, Velocity: {vel_change}")
        
        results.append({
            'name': name,
            'cfg': cfg,
            'initial_pos': positions[0],
            'final_pos': final_pos,
            'pos_change': pos_change,
            'initial_vel': velocities[0],
            'final_vel': final_vel,
            'vel_change': vel_change,
            'positions': positions,
            'velocities': velocities
        })
        
        env.close()
    
    # Compare results
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    
    baseline = results[0]  # Baseline case
    
    print(f"Baseline ({baseline['name']}):")
    print(f"  Final position: {baseline['final_pos']}")
    print(f"  Position change: {baseline['pos_change']}")
    print(f"  Final velocity: {baseline['final_vel']}")
    print(f"  Velocity change: {baseline['vel_change']}")
    
    print("\nDifferences from baseline:")
    
    working_params = []
    
    for result in results[1:]:
        pos_diff = result['final_pos'] - baseline['final_pos']
        vel_diff = result['final_vel'] - baseline['final_vel']
        
        print(f"\n{result['name']}:")
        print(f"  Position difference: {pos_diff}")
        print(f"  Velocity difference: {vel_diff}")
        print(f"  Max position deviation: {np.max(np.abs(pos_diff)):.6f}")
        print(f"  Max velocity deviation: {np.max(np.abs(vel_diff)):.6f}")
        
        # Check if differences are significant
        pos_significant = np.max(np.abs(pos_diff)) > 1e-5
        vel_significant = np.max(np.abs(vel_diff)) > 1e-5
        
        if pos_significant or vel_significant:
            print(f"  ✓ SIGNIFICANT DIFFERENCE DETECTED!")
            if "mass" in result['name'].lower():
                working_params.append("MASS")
            elif "wind" in result['name'].lower():
                working_params.append("WIND")
            elif "com" in result['name'].lower():
                working_params.append("COM")
        else:
            print(f"  ✗ No significant difference")
    
    print("\n" + "="*80)
    
    # Final summary
    unique_working = list(set(working_params))
    
    if unique_working:
        print(f"✓ WORKING PARAMETERS: {', '.join(unique_working)}")
        print("  These parameters produce different dynamics.")
    else:
        print("✗ NO PARAMETERS APPEAR TO BE WORKING")
        print("  All configurations produce nearly identical results.")
    
    if "MASS" not in unique_working:
        print("\n⚠  MASS configuration appears to not be working")
    if "WIND" not in unique_working:
        print("⚠  WIND configuration appears to not be working")
    if "COM" not in unique_working:
        print("⚠  CENTER OF MASS configuration appears to not be working")
    
    print("="*80)
    
    return results, unique_working


if __name__ == "__main__":
    test_parameter_effects() 