"""Compare resampling methods and compute motion features."""
import sys as _archive_sys
_RUN_ARCHIVED_DEMO = __name__ == '__main__' and '--run-archived-demo' in _archive_sys.argv

import numpy as np
import matplotlib.pyplot as plt




def resample_trajectory_nearest(trajectory, frequency, std_dev_fraction):
    positions = trajectory['positions']
    times = trajectory['times']
    
    # 计算目标时间间隔
    time_step = 1.0 / frequency
    
    # 计算高斯随机偏移量的标准差
    std_dev = time_step / std_dev_fraction
    
    # 初始化重采样后的时间和位置
    # resampled_times = [times[0]]  # 确保第一个点被包含
    # resampled_positions = [positions[0]]  # 确保第一个点的位置被包含
    resampled_times = []  # 确保第一个点被包含
    resampled_positions = []  # 确保第一个点的位置被包含
    
    current_time = times[0]
    end_time = times[-1]
    
    for i in range(1, len(times)):
        # 如果下一个点的时间间隔大于设定的时间间隔，挑选该点
        if times[i] - current_time >= time_step-time_step*0.04:
            resampled_times.append(times[i])
            resampled_positions.append(positions[i])
            
            # 更新当前时间，考虑时间间隔和高斯随机性
            # current_time = times[i] + np.random.normal(0, std_dev)
            current_time = times[i] 
    
    # 如果最后一个采样时间点小于实际终点时间
    if resampled_times[-1] < end_time:
        # 生成下一个时间点
        next_time = resampled_times[-1] + time_step + np.random.normal(0, std_dev)
        
        # 如果生成的下一个时间点超过了终点时间，将其限制为终点时间
        if next_time > end_time:
            next_time = end_time
        
        resampled_times.append(next_time)
        resampled_positions.append(positions[-1])
    
    return {'positions': np.array(resampled_positions), 'times': np.array(resampled_times)}


def resample_trajectory(trajectory, frequency, std_dev_fraction):
    positions = trajectory['positions']
    times = trajectory['times']
    
    # Calculate the time step based on the desired frequency
    time_step = 1.0 / frequency
    
    # Calculate the Gaussian standard deviation
    std_dev = time_step / std_dev_fraction
    
    # Create an array of resampled times with Gaussian randomness
    start_time = times[0]
    end_time = times[-1]
    
    resampled_times = np.arange(start_time, end_time, time_step)
    resampled_times += np.random.normal(0, std_dev, resampled_times.shape)
    
    # Ensure resampled times are within the original time range
    resampled_times = np.clip(resampled_times, start_time, end_time)
    
    # Interpolate positions at the resampled times
    resampled_positions = np.array([
        np.interp(resampled_times, times, positions[:, i])
        for i in range(positions.shape[1])
    ]).T
    
    return {'positions': resampled_positions, 'times': resampled_times}

def resample_trajectories(trajectories, frequency=500, std_dev_fraction=20):
    resampled_trajectories = []
    for trajectory in trajectories:
        resampled_trajectory = resample_trajectory_nearest(trajectory, frequency, std_dev_fraction)
        resampled_trajectories.append(resampled_trajectory)
    return resampled_trajectories


def read_trajectories(filename):
    trajectories = []
    current_trajectory = {'positions': [], 'times': []}
    
    with open(filename, 'r') as file:
        for line in file:
            line = line.strip()
            if line == "":
                # 空行表示轨迹结束
                if current_trajectory['positions']:
                    # 转换为 NumPy 数组并添加到轨迹列表
                    positions = np.array(current_trajectory['positions'])
                    times = np.array(current_trajectory['times'])
                    trajectories.append({'positions': positions, 'times': times})
                    current_trajectory = {'positions': [], 'times': []}
            else:
                # 解析每行数据
                x, y, time = map(float, line.split(','))
                current_trajectory['positions'].append([x, y])
                current_trajectory['times'].append(time)
    
    # 添加最后一个轨迹（如果文件没有以空行结束）
    if current_trajectory['positions']:
        positions = np.array(current_trajectory['positions'])
        times = np.array(current_trajectory['times'])
        trajectories.append({'positions': positions, 'times': times})
    resampled_trajectories =trajectories
    # resampled_trajectories = resample_trajectories(trajectories)
    return resampled_trajectories



def compute_speeds(positions, times):
    # Compute differences in positions and times
    position_diffs = np.diff(positions, axis=0)
    time_diffs = np.diff(times)
    
    # Compute speeds, with potential division by zero handling
    speeds = np.linalg.norm(position_diffs, axis=1) / time_diffs
    
    # Handle division by zero by using the previous speed where time_diffs is zero
    speeds_with_handling = np.copy(speeds)
    zero_time_diff_indices = np.where(time_diffs == 0)[0]
    
    for index in zero_time_diff_indices:
        if index > 0:
            speeds_with_handling[index] = speeds_with_handling[index - 1]
        else:
            speeds_with_handling[index] = 0  # Or some other default value if there's no previous speed

    return speeds_with_handling

def compute_accelerations(speeds, times):
    accelerations = np.diff(speeds) / np.diff(times[:-1])
    return accelerations

def compute_distances(points, reference_point):
    return np.linalg.norm(points - reference_point, axis=1)

def compute_directions(points, reference_point):
    directions = points - reference_point
    norms = np.linalg.norm(directions, axis=1).reshape(-1, 1)
    res = np.where(norms > 0, directions / norms, 0)
    return res
def compute_differencesea(positions):
    differences = []
    distance=[]
    for i in range(len(positions) - 1):
        diff = np.array(positions[i + 1]) - np.array(positions[i])
        differences.append(diff.tolist())
        distance .append(np.sqrt(np.dot(diff, diff))) 
    # Add a zero vector for the last position as it has no next point
    differences.append([0, 0])
    distance .append(0) 
    return differences,distance



def compute_differences(positions,endpoint):
    differences = []
    angle=[]
    for i in range(len(positions) - 1):
        diff = np.array(positions[i + 1]) - np.array(positions[i])
        endpointdir=endpoint-np.array(positions[i])
        diff1=diff-endpointdir
        # endpointdirang=np.arctan2(endpointdir[1], endpointdir[0])
        # diffang=np.arctan2(diff[1], diff[0])
        # angle.append(diffang-endpointdirang) 
        angle.append(np.arctan2(diff1[1], diff1[0])) 
        differences.append(diff.tolist())
    # Add a zero vector for the last position as it has no next point
    differences.append([0, 0])
    angle.append(0) 
    return differences,angle



def mpplttrad(trajectories):
    for tempi in np.arange(len(trajectories)):
        time1 = trajectories[tempi]['times']
        time1np=np.array(time1)
        timedif=np.diff(time1np)

        positions = trajectories[tempi]['positions']
        diffpo,dis1=compute_differencesea(positions)
        samx = positions[:, 0]
        samy = positions[:, 1]
        
        # plt.figure()
        plt.figure(figsize=(10, 16))  # 设置图形的宽度为10英寸，高度为6英寸

        plt.clf()
        plt.subplot(5, 1, 1)  # 2行2列的子图布局，当前是第1个子图
        plt.plot(samx-samx[0], samy-samy[0], marker='.')
        x_min, x_max = plt.xlim()  # 获取当前x轴的范围
        y_min, y_max = plt.ylim()  # 获取当前y轴的范围
        # 确定x轴和y轴的共同范围
        common_min = min(x_min, y_min)
        common_max = max(x_max, y_max)

        # 设置x轴和y轴的范围为相同的范围
        plt.xlim(common_min, common_max)
        plt.ylim(common_min, common_max)

        # 可以选择隐藏刻度值
        plt.xticks([])
        plt.yticks([])


        plt.title('Generated Trajectory')
        plt.xlabel('X')
        plt.ylabel('Y')
        # plt.legend(['AI','humen'])

        plt.subplot(5, 1, 2)  # 2行2列的子图布局，当前是第1个子图
        plt.plot(timedif)
        
        plt.subplot(5, 1, 3)  # 2行2列的子图布局，当前是第1个子图
        plt.plot(dis1)
        plt.subplot(5, 1, 4)  # 2行2列的子图布局，当前是第1个子图
        plt.plot(np.diff(np.array(samx)))
        
        plt.subplot(5, 1, 5)  # 2行2列的子图布局，当前是第1个子图
        plt.plot(np.diff(np.array(samy)))
        # plt.plot(samy)
        plt.show()


# filename = 'mousedrag.txt'  # 替换为实际的文件路径
# trajectories = read_trajectories(filename)

if _RUN_ARCHIVED_DEMO:
    a=1


