"""Group scalar speeds with a three-component Gaussian mixture."""
import sys as _archive_sys
_RUN_ARCHIVED_DEMO = __name__ == '__main__' and '--run-archived-demo' in _archive_sys.argv

import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture

def read_mouse_data(file_path):
    lineallpos = []
    lineallspeed = []
    lineallacc = []
    
    with open(file_path, 'r') as f:
        for line in f:
            if "start " in line:
                linpostemp = []
                linespeedtemp = []
                lineacctemp = []
                parts = line.split('(')
                parts1 = parts[1].split(',')[1].strip('\n')
                x = int(parts[1].split(',')[0])
                y = int(parts[1].split(',')[1].strip(')\n'))
                linpostemp.append([x, y])
            
            if "Speed" in line:
                parts = line.split(',')
                x = int(parts[0].split('(')[1])
                y = int(parts[1].split(')')[0])
                speed = float(parts[3].split(': ')[1])
                acceleration = float(parts[4].split(': ')[1].strip('\n'))
                linespeedtemp.append(speed)
                lineacctemp.append(acceleration)
                linpostemp.append([x, y])
            
            if "end" in line:
                lineallpos.append(linpostemp)
                lineallspeed.append(linespeedtemp)
                lineallacc.append(lineacctemp)
    
    return lineallpos, lineallspeed, lineallacc

def fit_gmm(all_speeds):
    # Reshape data for GMM
    all_speeds = np.array(all_speeds).reshape(-1, 1)
    
    # Fit GMM
    gmm = GaussianMixture(n_components=3, random_state=0)
    gmm.fit(all_speeds)
    
    # Predict labels
    labels = gmm.predict(all_speeds)
    
    # Sort components by mean value to label them as Low, Medium, High
    means = gmm.means_.flatten()
    sorted_indices = np.argsort(means)
    label_map = {sorted_indices[0]: 'Low', sorted_indices[1]: 'Medium', sorted_indices[2]: 'High'}
    labeled_speeds = [label_map[label] for label in labels]
    
    return gmm, labeled_speeds

def categorize_speeds(lineallspeed, labeled_speeds):
    categorized_speeds = []
    idx = 0
    for sample in lineallspeed:
        categorized_sample = []
        for speed in sample:
            category = labeled_speeds[idx]
            categorized_sample.append((speed, category))
            idx += 1
        categorized_speeds.append(categorized_sample)
    return categorized_speeds
def plot_positions(lineallpos):
    plt.figure(figsize=(12, 8))
    
    # 颜色映射
    colors = plt.cm.jet(range(len(lineallpos)))
    
    for i, positions in enumerate(lineallpos):
        x_coords = [pos[0] for pos in positions]
        y_coords = [pos[1] for pos in positions]
        plt.plot(x_coords, y_coords, color=colors[i], label=f'Sample {i+1}')
    
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.title('Mouse Positions for Each Sample')
    plt.legend()
    plt.show()


def plot_positions_separately(lineallpos):
    for i, positions in enumerate(lineallpos):
        plt.figure(figsize=(10, 6))
        x_coords = [pos[0] for pos in positions]
        y_coords = [pos[1] for pos in positions]
        
        plt.plot(x_coords, y_coords, marker='o', color='b', linestyle='-', label=f'Sample {i+1}')
        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.title(f'Mouse Positions for Sample {i+1}')
        plt.legend()
        plt.grid(True)
        plt.show()

def plot_categorized_speeds(categorized_speeds):
    colors = {'Low': 'blue', 'Medium': 'green', 'High': 'red'}
    plt.figure(figsize=(10, 6))
    
    for i, sample in enumerate(categorized_speeds):
        speeds = [entry[0] for entry in sample]
        categories = [entry[1] for entry in sample]
        color_map = [colors[category] for category in categories]
        plt.scatter(range(len(speeds)), speeds, color=color_map, label=f'Sample {i+1}', marker='o')
        plt.show()
    
    plt.title('Speed Categorization')
    plt.xlabel('Step')
    plt.ylabel('Speed')
    plt.legend()
    plt.show()

# File path to your data file
if _RUN_ARCHIVED_DEMO:
    mouse_traj_file = 'mousetraj.txt'

    # Read data
    lineallpos, lineallspeed, lineallacc = read_mouse_data(mouse_traj_file)
    plot_positions_separately(lineallpos)

    # Combine all speed values from all samples
    all_speeds = [speed for sample in lineallspeed for speed in sample]

    # Fit GMM and categorize speeds
    gmm, labeled_speeds = fit_gmm(all_speeds)

    # Categorize speeds
    categorized_speeds = categorize_speeds(lineallspeed, labeled_speeds)

    # Plot categorized speeds
    plot_categorized_speeds(categorized_speeds)

