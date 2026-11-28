"""Offline numerical WindMouse experiment.

WindMouse algorithm copyright (C) 2021 Ben Land.
Adapted from https://ben.land/post/2021/04/25/windmouse-human-mouse-movement/
Licensed under GNU GPL version 3. See COPYING in this folder.
This variant uses a maximum step size of 10.
"""
import numpy as np
sqrt3 = np.sqrt(3)
sqrt5 = np.sqrt(5)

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
            # This offline experiment records coordinates without controlling input devices.
            move_mouse(current_x:=move_x,current_y:=move_y)
    return current_x,current_y


def generate_points(start, end, seed=42, gravity=9, wind=3, max_velocity=10, damping_distance=12):
    """Return a coordinate array only; the callback appends to a Python list."""
    values = np.asarray([*start, *end, gravity, wind, max_velocity, damping_distance], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('All inputs must be finite numbers.')
    if min(gravity, max_velocity, damping_distance) <= 0 or wind < 0:
        raise ValueError('Gravity, max velocity and damping distance must be positive; wind nonnegative.')
    np.random.seed(seed)
    points = [list(start)]
    wind_mouse(*start, *end, G_0=gravity, W_0=wind, M_0=max_velocity,
               D_0=damping_distance, move_mouse=lambda x, y: points.append([x, y]))
    return np.asarray(points)


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='Generate numerical WindMouse coordinates; no live input control.')
    parser.add_argument('--start', type=float, nargs=2, default=(0, 0), metavar=('X', 'Y'))
    parser.add_argument('--end', type=float, nargs=2, default=(500, 300), metavar=('X', 'Y'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gravity', type=float, default=9)
    parser.add_argument('--wind', type=float, default=3)
    parser.add_argument('--max-velocity', type=float, default=10)
    parser.add_argument('--damping-distance', type=float, default=12)
    parser.add_argument('--output', type=Path, default=Path('outputs/wind_coordinates.csv'))
    args = parser.parse_args()
    points = generate_points(args.start, args.end, args.seed, args.gravity, args.wind,
                             args.max_velocity, args.damping_distance)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(args.output, points, delimiter=',', header='x_px,y_px', comments='')
    print(f'Saved {len(points)} numerical points. No timing model is attached.')


if __name__ == '__main__':
    main()
