"""Measure elapsed time, distance and velocity between pointer movements."""
import math

# Recorder supplies a clock and output streams for each session.
time = None
open = None

last_position = None
last_move_time = None
mouse_trajectory_file = None
mouse_trajectory_vel_file = None

def calculate_interval(last_time):
    current_time = time.time()
    interval = current_time - last_time
    return current_time, interval

def calculate_distance(p1, p2):
    return math.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

def calculate_velocity(distance, interval):
    if interval == 0:
        return 0
    return distance / interval

def on_move(x, y):
    global last_position, last_move_time
    current_time, move_interval = calculate_interval(last_move_time if last_move_time else time.time())
    distance = calculate_distance(last_position[:2], (x, y)) if last_position else 0
    velocity = calculate_velocity(distance, move_interval)
    
    mouse_trajectory_file.write(f'move: ({x}, {y}), distance: {distance}, time: {current_time}, interval: {move_interval}\n')
    mouse_trajectory_file.flush()
    
    mouse_trajectory_vel_file.write(f'velocity: {velocity}\n')
    mouse_trajectory_vel_file.flush()
    
    last_position = (x, y, current_time)
    last_move_time = current_time
