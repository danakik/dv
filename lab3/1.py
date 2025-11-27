import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import animation

fig = plt.figure()
fig.set_dpi(100)
fig.set_size_inches(7, 6.5)

ax = plt.axes(xlim=(-10, 10), ylim=(-10, 10))
ax.set_aspect("equal")
ax.set_title("Student 5 — Rectangle moving along an ellipse")

rect_width = 3
rect_height = 2

rect = mpatches.Rectangle((-1.5, -1), rect_width, rect_height, fc="orange")
ax.add_patch(rect)

a = 6
b = 3

def init():
    rect.set_xy((-rect_width/2, -rect_height/2))
    return rect,

def animate(i):
    t = np.radians(i)
    cx = a * np.cos(t)
    cy = b * np.sin(t)
    rect.set_xy((cx - rect_width/2, cy - rect_height/2))
    return rect,

anim = animation.FuncAnimation(
    fig, animate, init_func=init,
    frames=360, interval=20, blit=True
)

plt.show()

