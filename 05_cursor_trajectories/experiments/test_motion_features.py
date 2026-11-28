"""Plot drag positions and analyze speed and acceleration."""
import numpy as np
import matplotlib.pyplot as plt

def read_mouse_data(file_path):
    speeds = []
    accelerations = []
    lineallpos=[]
    lineallspeed=[]
    lineallacc=[]
    with open(file_path, 'r') as f:
        for line in f:
            if "start " in line:

                linpostemp=[]
                linespeedtemp=[]
                lineacctemp=[]
                parts = line.split('(')
                parts1 = parts[1].split(',')[1].strip('\n')
                x=int(parts[1].split(',')[0])
                y=int(parts[1].split(',')[1].strip(')\n'))
                linpostemp.append([x,y])

            if "Speed" in line:
                parts = line.split(',')
                x=int(parts[0].split('(')[1])
                y=int(parts[1].split(')')[0])
                speed = float(parts[3].split(': ')[1])
                acceleration = float(parts[4].split(': ')[1].strip('\n'))
                linespeedtemp.append(speed)
                lineacctemp.append(acceleration)
                linpostemp.append([x,y])
            if "end" in line:
                lineallpos.append(linpostemp)
                lineallspeed.append(linespeedtemp)
                lineallacc.append(lineacctemp)

    return lineallpos, lineallspeed,lineallacc

def plot_all_samples(lineallspeed, lineallacc):
    # Plot all speeds
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    for i, speeds in enumerate(lineallspeed):
        plt.plot(speeds, marker='.', label=f'Sample {i+1}')
        plt.show()
    plt.title('All Samples - Speed')
    plt.xlabel('Step')
    plt.ylabel('Speed')
    plt.legend()
    
    # Plot all accelerations
    plt.subplot(1, 2, 2)
    for i, accelerations in enumerate(lineallacc):
        plt.plot(accelerations, marker='o', label=f'Sample {i+1}')
    plt.title('All Samples - Acceleration')
    plt.xlabel('Step')
    plt.ylabel('Acceleration')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

def read_mouse_dataOld(file_path):
    speeds = []
    accelerations = []

    with open(file_path, 'r') as f:
        for line in f:
            if "start " in line:
                lintemp=[]
            if "Speed" in line:
                parts = line.split(',')
                speed = float(parts[3].split(': ')[1])
                acceleration = float(parts[4].split(': ')[1].strip('\n'))
                speeds.append(speed)
                accelerations.append(acceleration)

    return speeds, accelerations

def plot_mouse_data(lineallpos, lineallspeed, lineallacc):
    num_samples = len(lineallpos)
    
    for i in range(num_samples):
        # Plot positions
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 3, 1)
        positions = lineallpos[i]
        xs, ys = zip(*positions)
        plt.plot(xs, ys, marker='o')
        plt.title(f'Sample {i+1} - Position')
        plt.xlabel('X')
        plt.ylabel('Y')
        
        # Plot speeds
        plt.subplot(1, 3, 2)
        speeds = lineallspeed[i]
        plt.plot(speeds, marker='o')
        plt.title(f'Sample {i+1} - Speed')
        plt.xlabel('Step')
        plt.ylabel('Speed')
        
        # Plot accelerations
        plt.subplot(1, 3, 3)
        accelerations = lineallacc[i]
        plt.plot(accelerations, marker='o')
        plt.title(f'Sample {i+1} - Acceleration')
        plt.xlabel('Step')
        plt.ylabel('Acceleration')
        
        plt.tight_layout()
        plt.show()

def analyze_mouse_trajectories(file_path):
    lineallpos, lineallspeed, lineallacc = read_mouse_data(mouse_traj_file)

    # Plot data
    plot_all_samples(lineallspeed, lineallacc)

def analyze_mouse_drags(file_path):
    speeds, accelerations = read_mouse_data(file_path)
    print(f"Average speed for mouse drag: {np.mean(speeds):.4f}")
    print(f"Average acceleration for mouse drag: {np.mean(accelerations):.4f}")
    plot_histogram(speeds, "Mouse Drag Speeds", "Speed", "Frequency")
    plot_histogram(accelerations, "Mouse Drag Accelerations", "Acceleration", "Frequency")
