#!/usr/bin/env python3
"""
Test script to verify that wheel and floor friction configurations actually affect car dynamics.
"""

import gymnasium as gym
import sym2real.envs
import numpy as np


class FrictionTestConfig:
    """Config class to test friction effects."""
    
    def __init__(self, wheel_friction=0.6, floor_friction=0.4):
        class EnvParams:
            mass = 0.027
        
        class Overrides:
            reference_type = 'hover'
        
        # Set friction values after class creation
        env_params = EnvParams()
        env_params.wheel_friction = wheel_friction
        env_params.floor_friction = floor_friction
        
        self.env_params = env_params
        self.overrides = Overrides()


def test_friction_effects():
    """Test if changing wheel and floor friction has visible effects on car dynamics."""
    
    print("="*80)
    print("TESTING WHEEL AND FLOOR FRICTION CONFIGURATION EFFECTS")
    print("="*80)
    
    # Test configurations
    configs = [
        ("Baseline (wheel=0.6, floor=0.3)", FrictionTestConfig(wheel_friction=2.0, floor_friction=0.5)),
        ("High wheel friction (wheel=1.5)", FrictionTestConfig(wheel_friction=1.5, floor_friction=0.3)),
        ("Low wheel friction (wheel=0.2)", FrictionTestConfig(wheel_friction=0.2, floor_friction=0.3)),
        ("High floor friction (floor=1.0)", FrictionTestConfig(wheel_friction=0.6, floor_friction=1.0)),
        ("Low floor friction (floor=0.1)", FrictionTestConfig(wheel_friction=0.6, floor_friction=0.1)),
        ("Low everything (wheel=0.25, floor=0.1)", FrictionTestConfig(wheel_friction=0.25, floor_friction=0.1)),
    ]
    
    # Use an action that should show friction effects
    action = [0.2, 1.0]  # Steering + acceleration to see sliding/grip effects
    num_steps = 20
    
    results = []
    
    for name, cfg in configs:
        print(f"\n--- {name} ---")
        
        env = gym.make('MushrCar-v0', cfg=cfg, render_mode='rgb_array')
        obs, _ = env.reset(seed=42)  # Fixed seed for consistency
        
        print(f"Config: wheel_friction={cfg.env_params.wheel_friction}, floor_friction={cfg.env_params.floor_friction}")
        print(f"Initial - Position: {obs[:2]}, Velocity: {obs[2:4]}")
        
        positions = [obs[:2].copy()]
        velocities = [obs[2:4].copy()]
        orientations = [obs[4:7].copy()]
        
        # Take several steps with the same action
        for step in range(num_steps):
            obs, reward, terminated, truncated, info = env.step(action)
            positions.append(obs[:2].copy())
            velocities.append(obs[2:4].copy())
            orientations.append(obs[4:7].copy())
            
            if step < 3:  # Print first few steps
                print(f"Step {step+1:2d} - Position: {obs[:2]}, Velocity: {obs[2:4]}")
        
        final_pos = positions[-1]
        final_vel = velocities[-1]
        final_orient = orientations[-1]
        
        # Calculate trajectory metrics
        pos_change = final_pos - positions[0]
        vel_change = final_vel - velocities[0]
        orient_change = final_orient - orientations[0]
        
        # Calculate total distance traveled
        total_distance = np.sum([np.linalg.norm(positions[i+1] - positions[i]) for i in range(len(positions)-1)])
        max_speed = np.max([np.linalg.norm(vel) for vel in velocities])
        
        print(f"Final - Position: {final_pos}, Velocity: {final_vel}")
        print(f"Total change - Position: {pos_change}, Velocity: {vel_change}")
        print(f"Total distance: {total_distance:.4f}, Max speed: {max_speed:.4f}")
        
        results.append({
            'name': name,
            'cfg': cfg,
            'initial_pos': positions[0],
            'final_pos': final_pos,
            'pos_change': pos_change,
            'initial_vel': velocities[0],
            'final_vel': final_vel,
            'vel_change': vel_change,
            'total_distance': total_distance,
            'max_speed': max_speed,
            'positions': positions,
            'velocities': velocities,
            'orientations': orientations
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
    print(f"  Total distance: {baseline['total_distance']:.4f}")
    print(f"  Max speed: {baseline['max_speed']:.4f}")
    
    print("\nDifferences from baseline:")
    
    working_params = []
    
    for result in results[1:]:
        pos_diff = result['final_pos'] - baseline['final_pos']
        vel_diff = result['final_vel'] - baseline['final_vel']
        distance_diff = result['total_distance'] - baseline['total_distance']
        speed_diff = result['max_speed'] - baseline['max_speed']
        
        print(f"\n{result['name']}:")
        print(f"  Position difference: {pos_diff}")
        print(f"  Velocity difference: {vel_diff}")
        print(f"  Distance difference: {distance_diff:.4f}")
        print(f"  Max speed difference: {speed_diff:.4f}")
        print(f"  Max position deviation: {np.max(np.abs(pos_diff)):.6f}")
        print(f"  Max velocity deviation: {np.max(np.abs(vel_diff)):.6f}")
        
        # Check if differences are significant
        pos_significant = np.max(np.abs(pos_diff)) > 1e-4
        vel_significant = np.max(np.abs(vel_diff)) > 1e-4
        distance_significant = abs(distance_diff) > 1e-4
        speed_significant = abs(speed_diff) > 1e-4
        
        if pos_significant or vel_significant or distance_significant or speed_significant:
            print(f"  ✓ SIGNIFICANT DIFFERENCE DETECTED!")
            if "wheel" in result['name'].lower():
                working_params.append("WHEEL_FRICTION")
            if "floor" in result['name'].lower():
                working_params.append("FLOOR_FRICTION")
            if "everything" in result['name'].lower():
                working_params.append("COMBINED_FRICTION")
        else:
            print(f"  ✗ No significant difference")
    
    print("\n" + "="*80)
    
    # Final summary
    unique_working = list(set(working_params))
    
    if unique_working:
        print(f"✓ WORKING PARAMETERS: {', '.join(unique_working)}")
        print("  These friction parameters produce different dynamics.")
    else:
        print("✗ FRICTION PARAMETERS APPEAR TO NOT BE WORKING")
        print("  All configurations produce nearly identical results.")
    
    if "WHEEL_FRICTION" not in unique_working:
        print("\n⚠  WHEEL FRICTION configuration appears to not be working")
    if "FLOOR_FRICTION" not in unique_working:
        print("⚠  FLOOR FRICTION configuration appears to not be working")
    
    print("="*80)
    
    return results, unique_working


if __name__ == "__main__":
    test_friction_effects() 