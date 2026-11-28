"""Read coordinate and time sequences for individual drags."""
import sys as _archive_sys
_RUN_ARCHIVED_DEMO = __name__ == '__main__' and '--run-archived-demo' in _archive_sys.argv

# import numpy as np

# def read_trajectories(filename):
#     trajectories = []
#     current_trajectory = []
    
#     with open(filename, 'r') as file:
#         for line in file:
#             line = line.strip()
#             if line == "":
#                 # 空行表示轨迹结束
#                 if current_trajectory:
#                     trajectories.append(np.array(current_trajectory))
#                     current_trajectory = []
#             else:
#                 # 解析每行数据
#                 x, y, time = map(float, line.split(','))
#                 current_trajectory.append([x, y, time])
    
#     # 添加最后一个轨迹（如果文件没有以空行结束）
#     if current_trajectory:
#         trajectories.append(np.array(current_trajectory))
    
#     return trajectories

# # 示例使用
# filename = 'mousetraj.txt'  # 替换为实际的文件路径
# trajectories = read_trajectories(filename)

# # 打印读取到的轨迹
# for i, traj in enumerate(trajectories):
#     print(f"Trajectory {i+1}:")
#     print(traj)
import numpy as np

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
    
    return trajectories

# 示例使用
# filename = 'mousetraj.txt'  # 替换为实际的文件路径
# trajectories = read_trajectories(filename)

# # 打印读取到的轨迹
# for i, traj in enumerate(trajectories):
#     print(f"Trajectory {i+1}:")
#     print("Positions:\n", traj['positions'])
#     print("Times:\n", traj['times'])
#     print()

