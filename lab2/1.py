import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from numpy.linalg import eigh, norm

def scalar():
    x = np.linspace(0, 9, 200)
    y = np.linspace(0, 9, 200)
    X, Y = np.meshgrid(x, y)
    U = X**2 - X*Y

    dU_dx = 2 * X - Y
    dU_dy = -X

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    pcm = ax[0].pcolormesh(X, Y, U, shading='auto')
    fig.colorbar(pcm, ax=ax[0])
    ax[0].set_title("Scalar field u(x,y) = x^2 - x*y")

    skip = (slice(None, None, 12), slice(None, None, 12))
    ax[1].pcolormesh(X, Y, U, shading='auto', alpha=0.6)
    ax[1].quiver(X[skip], Y[skip], dU_dx[skip], dU_dy[skip], scale=80)
    ax[1].set_title("Gradient of u shown as vector field (quiver)")

    for a in ax:
        a.set_xlabel("x")
        a.set_ylabel("y")
    plt.suptitle("1) Scalar field and its gradient")
    plt.tight_layout()
    plt.show()


def vector2d():
    def Fx(x, y):
        return x + y

    def Fy(x, y):
        return x - y

    x = np.linspace(-9, 9, 30)
    y = np.linspace(-9, 9, 30)
    X, Y = np.meshgrid(x, y)
    U = Fx(X, Y)
    V = Fy(X, Y)

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    axs[0].quiver(X, Y, U, V)
    axs[0].set_title("Quiver: F(x,y) = (x+y, x-y)")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("y")

    axs[1].streamplot(X, Y, U, V, density=1.5, linewidth=1)
    axs[1].set_title("Streamplot (matplotlib)")

    def rk4_integrate(x0, y0, dt, steps):
        traj = np.zeros((steps, 2))
        traj[0] = [x0, y0]
        x, y = x0, y0
        for i in range(1, steps):
            k1x = Fx(x, y)
            k1y = Fy(x, y)
            k2x = Fx(x + 0.5*dt*k1x, y + 0.5*dt*k1y)
            k2y = Fy(x + 0.5*dt*k1x, y + 0.5*dt*k1y)
            k3x = Fx(x + 0.5*dt*k2x, y + 0.5*dt*k2y)
            k3y = Fy(x + 0.5*dt*k2x, y + 0.5*dt*k2y)
            k4x = Fx(x + dt*k3x, y + dt*k3y)
            k4y = Fy(x + dt*k3x, y + dt*k3y)
            x = x + dt*(k1x + 2*k2x + 2*k3x + k4x)/6.0
            y = y + dt*(k1y + 2*k2y + 2*k3y + k4y)/6.0
            traj[i] = [x, y]
            if abs(x) > 12 or abs(y) > 12:
                traj = traj[:i+1]
                break
        return traj

    starts = [(-8, -8), (-5, 0), (0, 5), (5, -3), (8, 8)]
    for s in starts:
        t = rk4_integrate(s[0], s[1], dt=0.05, steps=2000)
        axs[2].plot(t[:, 0], t[:, 1])
        axs[2].scatter([s[0]], [s[1]], s=30)
    axs[2].set_title("Manual streamlines (RK4 integration)")
    axs[2].set_xlim(-10, 10)
    axs[2].set_ylim(-10, 10)
    axs[2].set_xlabel("x")
    axs[2].set_ylabel("y")

    plt.suptitle("2) Plane vector field: quiver, streamplot and manual integration")
    plt.tight_layout()
    plt.show()


def vector3d():
    def F3x(x, y, z): return z - x - y
    def F3y(x, y, z): return x - y - z
    def F3z(x, y, z): return y - z - x

    rng = np.linspace(-4, 4, 8)
    X, Y, Z = np.meshgrid(rng, rng, rng)
    U = F3x(X, Y, Z)
    V = F3y(X, Y, Z)
    W = F3z(X, Y, Z)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    M = np.sqrt(U**2 + V**2 + W**2)
    M[M == 0] = 1
    ax.quiver(X, Y, Z, U/M, V/M, W/M, length=0.8, normalize=False)
    ax.set_title("3) 3D vector field quiver (normalized directions)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.tight_layout()
    plt.show()


def make_tensor_field(x, y, z):
    a = np.log(x + y + 1e-9)
    b = np.log(y + z + 1e-9)
    c = np.log(z + x + 1e-9)
    txy = np.log(x * y + 1.0) - 0.1 * np.sin(z)
    txz = np.log(x * z + 1.0) - 0.1 * np.sin(y)
    tyz = np.log(y * z + 1.0) - 0.1 * np.sin(x)
    T = np.array([[a + 0.5, txy, txz],
                  [txy, b + 0.5, tyz],
                  [txz, tyz, c + 0.5]])
    return T


def plot_glyph_ellipsoid(ax, center, tensor, glyph_scale=0.4, resolution=12):
    vals, vecs = eigh(tensor)
    vals = np.abs(vals) + 0.01
    radii = np.sqrt(vals)
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    Xs = (radii[0] * x) * glyph_scale
    Ys = (radii[1] * y) * glyph_scale
    Zs = (radii[2] * z) * glyph_scale
    pts = np.stack([Xs.flatten(), Ys.flatten(), Zs.flatten()], axis=0)
    rot = vecs
    pts_rot = rot @ pts
    Xr = pts_rot[0].reshape(Xs.shape) + center[0]
    Yr = pts_rot[1].reshape(Ys.shape) + center[1]
    Zr = pts_rot[2].reshape(Zs.shape) + center[2]
    ax.plot_surface(Xr, Yr, Zr, rstride=1, cstride=1, linewidth=0, antialiased=True, alpha=0.8)


def plot_glyph_cuboid(ax, center, tensor, glyph_scale=0.35):
    vals, vecs = eigh(tensor)
    vals = np.abs(vals) + 0.01
    half = np.sqrt(vals) * glyph_scale
    corners = np.array([[1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1],[-1,1,1],[-1,1,-1],[-1,-1,1],[-1,-1,-1]])
    corners = corners * half
    pts = (vecs @ corners.T).T + center
    edges = [(0,1),(0,2),(0,4),(7,6),(7,5),(7,3),(1,3),(1,5),(2,3),(2,6),(4,5),(4,6)]
    for e in edges:
        p1 = pts[e[0]]
        p2 = pts[e[1]]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color='k', linewidth=0.6)


def plot_glyph_cylinder(ax, center, tensor, glyph_scale=0.35, radius_factor=0.6, height_factor=1.2, resolution=20):
    vals, vecs = eigh(tensor)
    vals = np.abs(vals) + 0.01
    idx = np.argmax(vals)
    main_axis = vecs[:, idx]
    minor = np.delete(vals, idx)
    radius = np.sqrt(np.mean(minor)) * glyph_scale * radius_factor
    height = np.sqrt(vals[idx]) * glyph_scale * height_factor
    t = np.linspace(0, 2*np.pi, resolution)
    z = np.linspace(-height/2, height/2, 6)
    T, Z = np.meshgrid(t, z)
    Xc = radius * np.cos(T)
    Yc = radius * np.sin(T)
    Zc = Z
    w = main_axis / (norm(main_axis) + 1e-12)
    arbitrary = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(arbitrary, w)) > 0.9:
        arbitrary = np.array([0.0, 1.0, 0.0])
    u = np.cross(w, arbitrary)
    u = u / (norm(u) + 1e-12)
    v = np.cross(w, u)
    pts = (np.outer(u, Xc.flatten()) + np.outer(v, Yc.flatten()) + np.outer(w, Zc.flatten())).reshape(3, -1)
    Xr = pts[0].reshape(Xc.shape) + center[0]
    Yr = pts[1].reshape(Xc.shape) + center[1]
    Zr = pts[2].reshape(Xc.shape) + center[2]
    ax.plot_surface(Xr, Yr, Zr, linewidth=0, antialiased=True, alpha=0.8)


def plot_glyph_superquadric(ax, center, tensor, glyph_scale=0.35, e1=0.5, e2=1.0, resolution=30):
    vals, vecs = eigh(tensor)
    vals = np.abs(vals) + 0.01
    a = np.sqrt(vals[0]) * glyph_scale
    b = np.sqrt(vals[1]) * glyph_scale
    c = np.sqrt(vals[2]) * glyph_scale
    eta = np.linspace(-np.pi/2, np.pi/2, resolution)
    omega = np.linspace(-np.pi, np.pi, resolution)
    ET, OM = np.meshgrid(eta, omega)

    def sgnpow(x, p):
        return np.sign(x) * (np.abs(x) ** p)

    Xs = a * sgnpow(np.cos(ET), e1) * sgnpow(np.cos(OM), e2)
    Ys = b * sgnpow(np.cos(ET), e1) * sgnpow(np.sin(OM), e2)
    Zs = c * sgnpow(np.sin(ET), e1)
    pts = np.stack([Xs.flatten(), Ys.flatten(), Zs.flatten()], axis=0)
    pts_rot = vecs @ pts
    Xr = pts_rot[0].reshape(Xs.shape) + center[0]
    Yr = pts_rot[1].reshape(Xs.shape) + center[1]
    Zr = pts_rot[2].reshape(Xs.shape) + center[2]
    ax.plot_surface(Xr, Yr, Zr, linewidth=0, antialiased=True, alpha=0.85)


def tensor():
    xs = np.linspace(1.0, 5.0, 4)
    ys = np.linspace(1.0, 5.0, 4)
    zs = np.linspace(1.0, 5.0, 3)

    fig = plt.figure(figsize=(16, 12))

    ax1 = fig.add_subplot(221, projection='3d')
    ax1.set_title("Ellipsoids")
    for xi in xs:
        for yi in ys:
            for zi in zs:
                T = make_tensor_field(xi, yi, zi)
                plot_glyph_ellipsoid(ax1, (xi, yi, zi), T, glyph_scale=0.25, resolution=14)
    ax1.set_xlim(0.8, 5.2)
    ax1.set_ylim(0.8, 5.2)
    ax1.set_zlim(0.8, 5.2)

    ax2 = fig.add_subplot(222, projection='3d')
    ax2.set_title("Cuboids (boxes along principal axes)")
    for xi in xs:
        for yi in ys:
            for zi in zs:
                T = make_tensor_field(xi, yi, zi)
                plot_glyph_cuboid(ax2, (xi, yi, zi), T, glyph_scale=0.22)
    ax2.set_xlim(0.8, 5.2)
    ax2.set_ylim(0.8, 5.2)
    ax2.set_zlim(0.8, 5.2)

    ax3 = fig.add_subplot(223, projection='3d')
    ax3.set_title("Cylinders")
    for xi in xs:
        for yi in ys:
            for zi in zs:
                T = make_tensor_field(xi, yi, zi)
                plot_glyph_cylinder(ax3, (xi, yi, zi), T, glyph_scale=0.22)
    ax3.set_xlim(0.8, 5.2)
    ax3.set_ylim(0.8, 5.2)
    ax3.set_zlim(0.8, 5.2)

    ax4 = fig.add_subplot(224, projection='3d')
    ax4.set_title("Superquadrics (approx)")
    for xi in xs:
        for yi in ys:
            for zi in zs:
                T = make_tensor_field(xi, yi, zi)
                plot_glyph_superquadric(ax4, (xi, yi, zi), T, glyph_scale=0.22, e1=0.6, e2=0.7, resolution=26)
    ax4.set_xlim(0.8, 5.2)
    ax4.set_ylim(0.8, 5.2)
    ax4.set_zlim(0.8, 5.2)

    plt.suptitle("4) Tensor field visualization: ellipsoids, cuboids, cylinders, superquadrics")
    plt.tight_layout()
    plt.show()


def main():
    scalar()
    vector2d()
    vector3d()
    tensor()


if __name__ == "__main__":
    main()
