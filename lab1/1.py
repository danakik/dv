import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def y_func(x):
    return (1 + x * np.exp(-x)) / (2 + x**2) * np.sin(x)**2


def z_func(x):
    z = np.zeros_like(x)
    m1 = x < 0
    m2 = (x >= 0) & (x <= 1)
    m3 = x > 1
    z[m1] = (1 + 5 * x[m1]) / (3 + x[m1]**2)
    z[m2] = (np.sin(x[m2])**2) * np.sqrt(5 + x[m2])
    z[m3] = (np.sin(x[m3] + 1)**3) * np.exp(0.6 * x[m3])
    return z


x = np.linspace(-10, 10, 1000)
y = y_func(x)

plt.figure(figsize=(8,5))
plt.plot(x, y, label="y(x)")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Plot of the function y(x)")
plt.grid(True)
plt.legend()

plt.text(-9, max(y)*0.9,
         r"$y(x)=\frac{1 + x e^{-x}}{2 + x^2}\sin^2(x)$",
         fontsize=10, bbox=dict(facecolor='white', alpha=0.7))

plt.show()


x = np.linspace(-5, 5, 1000)
z = z_func(x)

plt.figure(figsize=(8,5))
plt.plot(x, z, label="z(x)")
plt.axvline(0, linestyle="--", color="gray")
plt.axvline(1, linestyle="--", color="gray")

plt.xlabel("x")
plt.ylabel("z")
plt.title("Piecewise-defined function z(x)")
plt.grid(True)
plt.legend()

text = (
"z(x) = (1+5x)/(3+x²), x<0\n"
"       sin²(x)*√(5+x), 0≤x≤1\n"
"       sin³(x+1)*e^{0.6x}, x>1"
)

plt.text(-4.5, max(z)*0.9, text,
         fontsize=9, bbox=dict(facecolor='white', alpha=0.8))

plt.show()


x = np.linspace(-2, 2, 300)
y = np.linspace(-2, 2, 300)
X, Y = np.meshgrid(x, y)

with np.errstate(all='ignore'):
    Z = 10 * Y * np.tan(X**3 + 1) + np.sin(X**2 - 10 * Y)

fig = plt.figure(figsize=(9,7))
ax = fig.add_subplot(111, projection="3d")

surf = ax.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, antialiased=True)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Surface:  z = 10y · tan(x³ + 1) + sin(x² − 10y)")
ax.grid(True)

fig.colorbar(surf, shrink=0.5, aspect=10)

plt.show()


a = 1.0
x = np.linspace(-2, 2, 400)
y = np.linspace(-2, 2, 400)
X, Y = np.meshgrid(x, y)

phi = np.arctan2(Y, X)
R2 = X**2 + Y**2
F = R2 - 2 * (a**2) * np.cos(2 * phi)

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X, Y, F, cmap='coolwarm', linewidth=0, antialiased=True)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Surface: z = ρ² − 2a²·cos(2φ)")
ax.grid(True)

fig.colorbar(surf, shrink=0.5, aspect=10)

plt.show()


a = 1.5
b = 1.0

x = np.linspace(-3, 3, 300)
y = np.linspace(-3, 3, 300)
X, Y = np.meshgrid(x, y)

Z = (X**2) / (2 * a**2) + (Y**2) / (2 * b**2)

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(X, Y, Z, cmap='plasma', linewidth=0, antialiased=True)

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Second-order surface: (x²/a²) + (y²/b²) = 2z")
ax.grid(True)

fig.colorbar(surf, shrink=0.5, aspect=10)

plt.show()


years = np.array([1900, 1913, 1929, 1938, 1950, 1960, 1970, 1980, 1990, 2000])

germany = np.array([21.5, 54, 58, 64.1, 36.5, 87.5, 185, 385, 600, 710])
france = np.array([22, 28.5, 40.5, 40, 31.5, 62.5, 140, 235, 330, 420])
uk = np.array([38.5, 54.3, 73, 76, 66, 105, 160, 235, 320, 400])
belgium = np.array([12.2, 15.5, 18.4, 18.6, 12.3, 27.5, 63, 112, 176, 214])

countries = ["Germany", "France", "UK", "Belgium"]
data = np.vstack([germany, france, uk, belgium]).T

plt.figure(figsize=(12, 6))

x = np.arange(len(years))
width = 0.2

plt.bar(x - 1.5*width, germany, width, label="Germany")
plt.bar(x - 0.5*width, france, width, label="France")
plt.bar(x + 0.5*width, uk, width, label="United Kingdom")
plt.bar(x + 1.5*width, belgium, width, label="Belgium")

plt.xlabel("Year")
plt.ylabel("Export (billion dollars, 2000 prices)")
plt.title("Global Merchandise Exports – 2D Bar Chart")
plt.xticks(x, years)
plt.grid(True)
plt.legend()

plt.show()


fig = plt.figure(figsize=(12, 7))
ax = fig.add_subplot(111, projection="3d")

xpos = np.repeat(np.arange(len(years)), 4)
ypos = np.tile(np.arange(4), len(years))
zpos = np.zeros(len(years) * 4)

dx = 0.5
dy = 0.5
dz = data.flatten()

ax.bar3d(xpos, ypos, zpos, dx, dy, dz)

ax.set_xticks(np.arange(len(years)) + dx/2)
ax.set_xticklabels(years, rotation=45)

ax.set_yticks(np.arange(4) + dy/2)
ax.set_yticklabels(countries)

ax.set_xlabel("Year")
ax.set_ylabel("Country")
ax.set_zlabel("Export (billion dollars)")
ax.set_title("Global Merchandise Exports – 3D Bar Chart")

plt.show()
