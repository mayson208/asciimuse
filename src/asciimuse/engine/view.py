"""Matrices for the camera and the light. Row-major: a point is moved with `matrix @ point`."""
import numpy as np


def look_at(eye, target, roll=0.0):
    eye, target = np.asarray(eye, "f8"), np.asarray(target, "f8")
    f = target - eye
    f /= max(np.linalg.norm(f), 1e-9)
    up = np.array([0, 0, -1.0]) if abs(f[1]) > 0.999 else np.array([0, 1.0, 0])
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    if roll:
        a = np.radians(roll)
        s, u = s * np.cos(a) + u * np.sin(a), u * np.cos(a) - s * np.sin(a)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov, aspect, near=0.1, far=300.0):
    k = 1 / np.tan(np.radians(fov) / 2)
    return np.array([[k / aspect, 0, 0, 0], [0, k, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]])


def light_box(sun, center, radius):
    """Straight light that covers a ball around the scene."""
    c = np.asarray(center, "f8")
    view = look_at(c + np.asarray(sun, "f8") * radius * 3, c)
    r = radius
    box = np.diag([1 / r, 1 / r, -1 / (2.5 * r), 1.0])
    box[2, 3] = -3 / 2.5
    return box @ view


def model_matrix(place, turn=0.0, size=1.0):
    a = np.radians(turn)
    c, s = np.cos(a) * size, np.sin(a) * size
    x, y, z = place
    return np.array([[c, 0, s, x], [0, size, 0, y], [-s, 0, c, z], [0, 0, 0, 1.0]])
