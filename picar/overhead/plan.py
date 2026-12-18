"""Reference path round circular obstacles that the car can actually drive.

The MPC keeps the car clear of obstacles by itself, but with a straight reference it ends up
beside the goal after a detour, and a path that ignores the turning circle (0.66 m across, in
an area under a metre wide) is one the car leaves at the first corner.  So the reference is
searched over what the car can do: from its pose it may go straight or along arcs no tighter
than its turning radius (hybrid A*: continuous poses, visited set on a grid of position and
heading).  The MPC then follows a feasible route to the goal, and its own obstacle term only
has to absorb model error.
"""
import heapq
import math

import numpy as np


def _blocked(x, y, th, obstacles, inflate, box, body):
    if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
        return True
    c, s = math.cos(th), math.sin(th)
    for ox, oy, r in obstacles:
        need = r + inflate
        for o in body:
            if math.hypot(x + o * c - ox, y + o * s - oy) < need:
                return True
    return False


def plan_route(start, goal, obstacles, area, inflate, radius=0.37, body=(0.0,), margin=0.05,
               step=0.05, cell=0.02, headings=72, tolerance=0.03, limit=400000):
    """Way points from the pose start = (x, y, heading) to the point goal.

    Every point of the path keeps the circles centred `body` metres ahead of it (along the
    heading) at least `inflate` away from the obstacles [(x, y, radius), ...], stays `margin`
    inside area, and no part turns tighter than `radius`.  Returns (points, ok); ok is False
    when the search finds no such path (points is then the straight line).
    """
    x0, y0, th0 = float(start[0]), float(start[1]), float(start[2])
    gx, gy = float(goal[0]), float(goal[1])
    obstacles = [tuple(map(float, o)) for o in obstacles]
    box = (area[0] + margin, area[1] + margin, area[2] - margin, area[3] - margin)
    straight = np.array([[x0, y0], [gx, gy]])
    if _blocked(x0, y0, th0, obstacles, inflate, (-math.inf, -math.inf, math.inf, math.inf), body):
        return straight, False                  # already closer than asked: leave it to the MPC
    curvatures = (0.0, 0.5 / radius, -0.5 / radius, 1.0 / radius, -1.0 / radius)

    def key(x, y, th):
        return (round(x / cell), round(y / cell), round(th / (2 * math.pi / headings)) % headings)

    def advance(x, y, th, k):
        # exact arc of length step at curvature k
        if k == 0.0:
            return x + step * math.cos(th), y + step * math.sin(th), th
        th2 = th + k * step
        return x + (math.sin(th2) - math.sin(th)) / k, y - (math.cos(th2) - math.cos(th)) / k, th2

    start_key = key(x0, y0, th0)
    nodes = {start_key: (x0, y0, th0, 0.0, None, 0.0)}      # x, y, heading, cost, parent key, curvature
    heap, done, count = [(math.hypot(gx - x0, gy - y0), 0, start_key)], set(), 0
    while heap and count < limit:
        _, _, k0 = heapq.heappop(heap)
        if k0 in done:
            continue
        done.add(k0)
        x, y, th, cost, _, k_prev = nodes[k0]
        if math.hypot(gx - x, gy - y) <= tolerance + step / 2:
            path = [(gx, gy)]
            while k0 is not None:
                path.append(nodes[k0][:2])
                k0 = nodes[k0][4]
            return np.array(path[::-1]), True
        for k in curvatures:
            nx, ny, nth = advance(x, y, th, k)
            # the start may stand outside the box (car placed at the edge): only obstacles count there
            lenient = (-math.inf, -math.inf, math.inf, math.inf) if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]) else box
            if _blocked(nx, ny, nth, obstacles, inflate, lenient, body):
                continue
            # prefer short paths; a little extra for turning and for changing the steering
            g = cost + step * (1 + 0.15 * abs(k) * radius) + 0.01 * abs(k - k_prev) * radius
            nk = key(nx, ny, nth)
            if nk in done or (nk in nodes and nodes[nk][3] <= g):
                continue
            nodes[nk] = (nx, ny, nth, g, k0, k)
            count += 1
            heapq.heappush(heap, (g + math.hypot(gx - nx, gy - ny), count, nk))
    return straight, False
