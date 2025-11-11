#!/usr/bin/env python3
"""
Test script to verify that center of mass (COM) configuration actually affects drone dynamics.
"""

import gymnasium as gym
import sym2real.envs
import numpy as np


class SimpleConfig:
    """Simple config class to test COM effects."""
    
    def __init__(self, com_x=0.0, com_y=0.0, com_z=0.0):
        class EnvParams:
            wind_x, wind_y, wind_z = 0, 0, 0
            mass = 0.027
        
        class Overrides:
            reference_type = 'hover'
        
        # Set the COM values after class creation
        env_params = EnvParams()
        env_params.com_x = com_x
        env_params.com_y = com_y
        env_params.com_z = com_z
        
        self.env_params = env_params
        self.overrides = Overrides()


def test_com_effect():
    """Test if changing COM has visible effect on drone dynamics."""
    
    print("="*60)
    print("TESTING CENTER OF MASS CONFIGURATION EFFECT")
    print("="*60)
    
    # Test configurations
    configs = [
        ("Default COM (0, 0, 0)", SimpleConfig(0.0, 0.0, 0.0)),
        ("Offset COM X (0.01, 0, 0)", SimpleConfig(0.01, 0.0, 0.0)),
        ("Offset COM Y (0, 0.01, 0)", SimpleConfig(0.0, 0.01, 0.0)),
        ("Offset COM Z (0, 0, 0.01)", SimpleConfig(0.0, 0.0, 0.01)),
    ]
    
    action = [0.5, 0.1, 0.0, 0.0]  # Small thrust + roll torque to see COM effect
    num_steps = 10
    
    results = []
    
    for name, cfg in configs:
        print(f"\n--- {name} ---")
        
        env = gym.make('CF2HoverMujocoEnvAttitudeRate-v0', cfg=cfg, render_mode='rgb_array')
        obs, _ = env.reset(seed=42)  # Fixed seed for consistency
        
        print(f"Initial state - Position: {obs[:3]}, Orientation: {obs[3:7]}")
        
        positions = [obs[:3].copy()]
        orientations = [obs[3:7].copy()]
        
        # Take several steps with the same action
        for step in range(num_steps):
            obs, reward, terminated, truncated, info = env.step(action)
            positions.append(obs[:3].copy())
            orientations.append(obs[3:7].copy())
            
            if step < 3:  # Print first few steps
                print(f"Step {step+1:2d} - Position: {obs[:3]}, Orientation: {obs[3:7]}")
        
        final_pos = positions[-1]
        final_orient = orientations[-1]
        
        # Calculate trajectory metrics
        pos_change = final_pos - positions[0]
        orient_change = final_orient - orientations[0]
        
        print(f"Final   - Position: {final_pos}, Orientation: {final_orient}")
        print(f"Change  - Position: {pos_change}, Orientation: {orient_change}")
        
        results.append({
            'name': name,
            'cfg': cfg,
            'initial_pos': positions[0],
            'final_pos': final_pos,
            'pos_change': pos_change,
            'initial_orient': orientations[0],
            'final_orient': final_orient,
            'orient_change': orient_change,
            'positions': positions,
            'orientations': orientations
        })
        
        env.close()
    
    # Compare results
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    baseline = results[0]  # Default COM case
    
    print(f"Baseline ({baseline['name']}):")
    print(f"  Final position: {baseline['final_pos']}")
    print(f"  Position change: {baseline['pos_change']}")
    print(f"  Final orientation: {baseline['final_orient']}")
    print(f"  Orientation change: {baseline['orient_change']}")
    
    print("\nDifferences from baseline:")
    for result in results[1:]:
        pos_diff = result['final_pos'] - baseline['final_pos']
        orient_diff = result['final_orient'] - baseline['final_orient']
        
        print(f"\n{result['name']}:")
        print(f"  Position difference: {pos_diff}")
        print(f"  Orientation difference: {orient_diff}")
        print(f"  Max position deviation: {np.max(np.abs(pos_diff)):.6f}")
        print(f"  Max orientation deviation: {np.max(np.abs(orient_diff)):.6f}")
        
        # Check if differences are significant
        if np.max(np.abs(pos_diff)) > 1e-6 or np.max(np.abs(orient_diff)) > 1e-6:
            print(f"  ✓ SIGNIFICANT DIFFERENCE DETECTED!")
        else:
            print(f"  ✗ No significant difference (COM might not be working)")
    
    print("\n" + "="*60)
    
    # Final verdict
    any_significant = False
    for result in results[1:]:
        pos_diff = result['final_pos'] - baseline['final_pos']
        orient_diff = result['final_orient'] - baseline['final_orient']
        if np.max(np.abs(pos_diff)) > 1e-6 or np.max(np.abs(orient_diff)) > 1e-6:
            any_significant = True
            break
    
    if any_significant:
        print("✓ CENTER OF MASS CONFIGURATION IS WORKING!")
        print("  Different COM values produce different dynamics.")
    else:
        print("✗ CENTER OF MASS CONFIGURATION APPEARS TO NOT BE WORKING")
        print("  All COM configurations produce identical results.")
    
    print("="*60)
    
    return results


if __name__ == "__main__":
    test_com_effect() 