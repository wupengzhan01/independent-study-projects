"""Group drag positions and write coordinate and time rows."""
import math

# Recorder supplies a clock and output streams for each session.
time = None
open = None

mouse_click_file = 'mouseclick.txt'
mouse_double_click_file = 'mousedoubleclick.txt'
mouse_traj_file = 'mousetraj.txt'
mouse_drag_file = 'mousedrag.txt'
last_click_time = None
last_click_position = None
double_click_detected = False
dragging = False
drag_start_time = None
drag_start_position = None
current_mouse_position = None
mouse_positions = []
release_time = None
last_move_time = None
move_current_position = None

def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def on_click(x, y, button, pressed):
    global last_click_time, last_click_position, double_click_detected, dragging, drag_start_time, drag_start_position, current_mouse_position,release_time

    current_time = time.time()
    
    if pressed:
        last_click_position = (x, y)
        last_click_time = current_time
        drag_start_time = current_time
        drag_start_position = (x, y)
        dragging = True
        current_mouse_position = (x, y)
        mouse_positions.clear()
        mouse_positions.append((current_time, x, y))
        if release_time and (current_time - release_time) < 0.5:
            with open(mouse_double_click_file, 'a') as f:
                f.write(f"Double click at ({last_click_position[0]}, {last_click_position[1]}) and ({x}, {y}), Interval: {current_time - release_time:.4f}s\n")
               
    else:
        # 记录释放时间
        release_time = current_time
        dragging = False
        if distance((x, y), last_click_position) > 5:
            # 认为是拖拽，不记录单击
            
            with open(mouse_drag_file, 'a') as f:
                for tempi in range(len(mouse_positions)):
                        last_time, last_x, last_y = mouse_positions[tempi]
                        f.write(f"{last_x}, {last_y}, {last_time:.6f}\n")
                f.write(f"\n")
                # f.write(f"Drag start at ({drag_start_position[0]}, {drag_start_position[1]})\n")
                # for tempi in range(len(mouse_positions)-1):
                #     last_time, last_x, last_y = mouse_positions[tempi]
                #     time1,x1,y1=mouse_positions[tempi+1]
                #     interval=time1-last_time
                #     if interval>0:
                #         distance1 = ((x1 - last_x) ** 2 + (y1 - last_y) ** 2) ** 0.5
                #         speed = distance1 / interval if interval > 0 else 0
                #         acceleration = speed / interval if interval > 0 else 0
                #         f.write(f"Position: ({x1}, {y1}), distant: {distance1:.4f}, Speed: {speed:.4f}, Acceleration: {acceleration:.4f}\n")
                # f.write(f"Drag end at ({x}, {y}), Duration: {current_time - drag_start_time:.4f}s\n\n")
            mouse_positions.clear()
        else:

            with open(mouse_click_file, 'a') as f:
                f.write(f"Click at ({last_click_position[0]}, {last_click_position[1]}) - Release at ({x}, {y}), Interval: {current_time - last_click_time:.4f}s\n")
            last_click_time = current_time
            last_click_position = (x, y)
            

    if not pressed and dragging:
        dragging = False

def on_move(x, y):
    # 1. 停止时间过长，不是拖拽模式 输出，清空
    # 2. 停止时间过长，是拖拽模式   不输出，继续记录
    # 3. 停止时间短，是拖拽模式    不输出，记录
    # 3. 停止时间短，不是拖拽模式  不输出，记录
    global current_mouse_position, mouse_positions
    global last_move_time,move_current_position
    current_time = time.time()
    if last_move_time:
        
        
        move_interval=current_time-last_move_time
        if move_interval>0.3 and not dragging:
            ## 不动了
            ## 停止时间过长，不是拖拽模式
            if len(mouse_positions)>3:
                # with open(mouse_traj_file, 'a') as f:
                #     f.write(f"move start at ({mouse_positions[0][1]}, {mouse_positions[0][2]})\n")
                    
                #     for tempi in range(len(mouse_positions)-1):
                #         last_time, last_x, last_y = mouse_positions[tempi]
                #         time1,x1,y1=mouse_positions[tempi+1]
                #         interval=time1-last_time
                #         if interval>0:
                            
                #             distance1 = ((x1 - last_x) ** 2 + (y1 - last_y) ** 2) ** 0.5
                #             speed = distance1 / interval if interval > 0 else 0
                #             acceleration = speed / interval if interval > 0 else 0
                #             f.write(f"Position: ({x1}, {y1}), distant: {distance1:.4f}, Speed: {speed:.4f}, Acceleration: {acceleration:.4f}\n")
                #     f.write(f"move end at ({mouse_positions[-1][1]}, {mouse_positions[-1][2]}), Duration: {mouse_positions[-1][0] - mouse_positions[0][0]:.4f}s\n\n")
                with open(mouse_traj_file, 'a') as f:
                    # f.write(f"move start at ({mouse_positions[0][1]}, {mouse_positions[0][2]})\n")
                    
                    for tempi in range(len(mouse_positions)):
                        last_time, last_x, last_y = mouse_positions[tempi]
                        f.write(f"{last_x}, {last_y}, {last_time:.6f}\n")
                    f.write(f"\n")
                    #     time1,x1,y1=mouse_positions[tempi+1]
                    #     interval=time1-last_time
                    #     if interval>0:
                            
                    #         distance1 = ((x1 - last_x) ** 2 + (y1 - last_y) ** 2) ** 0.5
                    #         speed = distance1 / interval if interval > 0 else 0
                    #         acceleration = speed / interval if interval > 0 else 0
                    #         f.write(f"Position: ({x1}, {y1}), distant: {distance1:.4f}, Speed: {speed:.4f}, Acceleration: {acceleration:.4f}\n")
                    # f.write(f"move end at ({mouse_positions[-1][1]}, {mouse_positions[-1][2]}), Duration: {mouse_positions[-1][0] - mouse_positions[0][0]:.4f}s\n\n")
            mouse_positions.clear()
            mouse_positions.append((current_time, x, y))

        else:
            ## 跟之前不同，则更新
            if move_current_position != (x, y):
                mouse_positions.append((current_time, x, y))
    ##更新
    last_move_time=current_time
    move_current_position=(x,y)
