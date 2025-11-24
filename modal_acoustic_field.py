"""
Modal GPU backend for ultrasound acoustic field simulation.
Run with: modal run modal_acoustic_field.py
"""

import modal
import numpy as np

app = modal.App("ultrasound-acoustic-field")

image = (
    modal.Image.micromamba(python_version="3.11")
    .pip_install(
        "numpy",
        "scipy",
        "matplotlib",
    )
)

@app.function(image=image, gpu="T4")
def simulate_acoustic_field(
    # Transducer parameters
    freq: float = 1e6,  # 1 MHz
    diameter: float = 0.025,  # 25 mm
    focus_depth: float = 0.05,  # 50 mm focal depth
    pressure_amplitude: float = 1e6,  # 1 MPa
    # Grid parameters
    nx: int = 128,
    ny: int = 128,
    nz: int = 256,
    dx: float = 0.0005,  # 0.5 mm resolution
):
    """
    Simulate 3D acoustic pressure field of a focused ultrasonic transducer.
    
    Returns:
        dict: Contains pressure field array and metadata
    """
    # Create spatial grid
    x = (np.arange(nx) - nx/2) * dx
    y = (np.arange(ny) - ny/2) * dx
    z = np.arange(nz) * dx
    
    # Create meshgrid for 3D coordinates
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    
    # Transducer parameters
    radius = diameter / 2
    k = 2 * np.pi * freq / 1500  # Wave number (assuming c = 1500 m/s)
    
    # Calculate pressure field using focused bowl transducer model
    # This is a simplified Rayleigh integral approximation
    pressure = np.zeros((nx, ny, nz), dtype=np.complex64)
    
    # Transducer surface (circular aperture at z=0)
    transducer_mask = (X[:,:,0]**2 + Y[:,:,0]**2) <= radius**2
    
    for iz in range(nz):
        # Distance from each transducer point to field point
        R = np.sqrt(X[:,:,0]**2 + Y[:,:,0]**2 + Z[:,:,iz]**2)
        
        # Apply focusing by adding phase delays
        R_focus = np.sqrt(X[:,:,0]**2 + Y[:,:,0]**2 + focus_depth**2)
        phase_delay = k * (R_focus - focus_depth)
        
        # Pressure contribution with focusing
        # Simplified version of Rayleigh integral
        with np.errstate(divide='ignore', invalid='ignore'):
            pressure[:,:,iz] = np.where(
                transducer_mask,
                pressure_amplitude * np.exp(1j * (k * R - phase_delay)) / R,
                0
            )
    
    # Take magnitude to get pressure amplitude
    pressure_magnitude = np.abs(pressure)
    
    # Find focal region metrics
    max_pressure = np.max(pressure_magnitude)
    focal_point = np.unravel_index(np.argmax(pressure_magnitude), pressure_magnitude.shape)
    focal_depth_actual = z[focal_point[2]]
    
    # Calculate -6dB beam width at focus
    focal_slice = pressure_magnitude[:, :, focal_point[2]]
    threshold = max_pressure / 2  # -6dB threshold
    above_threshold = focal_slice > threshold
    
    if above_threshold.any():
        x_indices = np.where(above_threshold.any(axis=1))[0]
        y_indices = np.where(above_threshold.any(axis=0))[0]
        beam_width_x = (x_indices[-1] - x_indices[0] + 1) * dx * 1000  # mm
        beam_width_y = (y_indices[-1] - y_indices[0] + 1) * dx * 1000  # mm
    else:
        beam_width_x = beam_width_y = 0
    
    return {
        "pressure_field": pressure_magnitude.tolist(),  # Convert to list for JSON serialization
        "grid_shape": [nx, ny, nz],
        "resolution_mm": dx * 1000,
        "metadata": {
            "max_pressure_MPa": max_pressure / 1e6,
            "focal_depth_mm": focal_depth_actual * 1000,
            "beam_width_x_mm": beam_width_x,
            "beam_width_y_mm": beam_width_y,
            "frequency_MHz": freq / 1e6,
            "transducer_diameter_mm": diameter * 1000,
        }
    }

@app.function(image=image)
def visualize_field(pressure_field, metadata):
    """Create visualization of the pressure field."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    
    pressure = np.array(pressure_field)
    nx, ny, nz = pressure.shape
    
    # Create figure with subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # XZ plane (side view)
    axes[0].imshow(pressure[nx//2, :, :].T, aspect='auto', cmap='hot')
    axes[0].set_title('XZ Plane (Side View)')
    axes[0].set_xlabel('Y [pixels]')
    axes[0].set_ylabel('Z [pixels]')
    
    # YZ plane (side view)  
    axes[1].imshow(pressure[:, ny//2, :].T, aspect='auto', cmap='hot')
    axes[1].set_title('YZ Plane (Side View)')
    axes[1].set_xlabel('X [pixels]')
    axes[1].set_ylabel('Z [pixels]')
    
    # XY plane at focus
    focal_idx = np.argmax(np.max(pressure, axis=(0,1)))
    axes[2].imshow(pressure[:, :, focal_idx], aspect='equal', cmap='hot')
    axes[2].set_title(f'XY Plane at Focus (z={focal_idx})')
    axes[2].set_xlabel('X [pixels]')
    axes[2].set_ylabel('Y [pixels]')
    
    plt.tight_layout()
    
    # Save to bytes
    import io
    import base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return img_base64

@app.local_entrypoint()
def main():
    """Test the simulation locally."""
    print("Simulating acoustic field on Modal...")
    
    # Run simulation with default parameters
    result = simulate_acoustic_field.remote()
    
    print("\n" + "="*50)
    print("SIMULATION COMPLETE!")
    print("="*50)
    print(f"Grid shape: {result['grid_shape']}")
    print(f"Resolution: {result['resolution_mm']:.1f} mm")
    print("\nField Characteristics:")
    for key, value in result['metadata'].items():
        print(f"  {key}: {value:.2f}")
    
    # Generate visualization
    print("\nGenerating visualization...")
    img_base64 = visualize_field.remote(
        result['pressure_field'], 
        result['metadata']
    )
    
    # Save visualization locally
    import base64
    with open("acoustic_field.png", "wb") as f:
        f.write(base64.b64decode(img_base64))
    print("Visualization saved to acoustic_field.png")
    
    return result