"""WindMouse parameter and coordinate-boundary experiments.
WindMouse copyright (C) 2021 Ben Land, GNU GPL version 3.
https://ben.land/post/2021/04/25/windmouse-human-mouse-movement/
See ../COPYING. The callback appends each point to the trajectory.
"""
import random
import numpy as np
Screenx, Screeny = 1920, 1080  # Nominal coordinate bounds in pixels.
sqrt3 = np.sqrt(3)
sqrt5 = np.sqrt(5)

def Get_xyRang(Orx,Ory,Tarx,Tary,G_0in=9,W_0in=3):
    Orx,Ory=FixPointScreen(Orx,Ory)
    Tarx,Tary=FixPointScreen(Tarx,Tary)

    points = []
    points1 = []
    wind_mouse(Orx,Ory,Tarx,Tary,G_0=random.randint(8,9),W_0=random.randint(3,4),move_mouse=lambda x,y: points.append([x,y]))

    points = np.asarray(points)
    points1 = np.asarray(points1)
    x_rang=[]
    y_rang=[]
    for temppoint in points:
        x_rang.append(temppoint[0])
        y_rang.append(temppoint[1])

    return x_rang,y_rang

def wind_mouse(start_x, start_y, dest_x, dest_y, G_0=9, W_0=3, M_0=10, D_0=12, move_mouse=lambda x,y: None):

    current_x,current_y = start_x,start_y
    v_x = v_y = W_x = W_y = 0
    while (dist:=np.hypot(dest_x-start_x,dest_y-start_y)) >= 1:
        W_mag = min(W_0, dist)
        if dist >= D_0:
            W_x = W_x/sqrt3 + (2*np.random.random()-1)*W_mag/sqrt5
            W_y = W_y/sqrt3 + (2*np.random.random()-1)*W_mag/sqrt5
        else:
            W_x /= sqrt3
            W_y /= sqrt3
            if M_0 < 3:
                M_0 = np.random.random()*3 + 3
            else:
                M_0 /= sqrt5
        v_x += W_x + G_0*(dest_x-start_x)/dist
        v_y += W_y + G_0*(dest_y-start_y)/dist
        v_mag = np.hypot(v_x, v_y)
        if v_mag > M_0:
            v_clip = M_0/2 + np.random.random()*M_0/2
            v_x = (v_x/v_mag) * v_clip
            v_y = (v_y/v_mag) * v_clip
        start_x += v_x
        start_y += v_y
        move_x = int(np.round(start_x))
        move_y = int(np.round(start_y))
        if current_x != move_x or current_y != move_y:
            # Offline callback only; no device or polling interaction is included.
            move_mouse(current_x:=move_x,current_y:=move_y)
    return current_x,current_y

def FixPointScreen(inx,iny):
    outx=min(max(20,inx),Screenx-50)
    outy=min(max(20,iny),Screeny-50)
    return outx,outy
