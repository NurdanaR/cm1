import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return x**2 - 2

def df(x):
    return 2*x

def newton_raphson(x0, tol=1e-6, max_iter=20):
    table = []
    x = x0
    for i in range(max_iter):
        fx = f(x)
        table.append([i, x, fx])
        if abs(fx) < tol:
            break
        x = x - fx / df(x)
    return table

def secant(x0, x1, tol=1e-6, max_iter=20):
    table = []
    for i in range(max_iter):
        fx0 = f(x0)
        fx1 = f(x1)
        table.append([i, x1, fx1])
        if abs(fx1) < tol:
            break
        x_temp = x1 - fx1*(x1 - x0)/(fx1 - fx0)
        x0, x1 = x1, x_temp
    return table

def false_position(a, b, tol=1e-6, max_iter=20):
    table = []
    if f(a)*f(b) >= 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    c = a
    for i in range(max_iter):
        c = b - f(b)*(b-a)/(f(b)-f(a))
        table.append([i, c, f(c)])
        if abs(f(c)) < tol:
            break
        if f(a)*f(c) < 0:
            b = c
        else:
            a = c
    return table

def muller(x0, x1, x2, tol=1e-6, max_iter=20):
    table = []
    for i in range(max_iter):
        f0, f1, f2 = f(x0), f(x1), f(x2)
        h0, h1 = x1-x0, x2-x1
        δ0 = (f1-f0)/h0
        δ1 = (f2-f1)/h1
        a = (δ1-δ0)/(h1+h0)
        b = a*h1 + δ1
        c = f2
        rad = np.sqrt(b**2 - 4*a*c)
        if abs(b+rad) > abs(b-rad):
            den = b + rad
        else:
            den = b - rad
        dx = -2*c/den
        x3 = x2 + dx
        table.append([i, x3, f(x3)])
        if abs(f(x3)) < tol:
            break
        x0, x1, x2 = x1, x2, x3
    return table

nr_table = newton_raphson(1.0)
sec_table = secant(0.0, 2.0)
fp_table = false_position(0.0, 2.0)
muller_table = muller(0.0, 1.0, 2.0)

def print_table(name, table):
    print(f"\n{name} Method:")
    print("Iter\tX\t\tf(X)")
    for row in table:
        print(f"{row[0]}\t{row[1]:.6f}\t{row[2]:.6f}")

print("---------------------------")
print("     f(x) = x^2 - 2")
print("---------------------------")

print_table("Newton-Raphson", nr_table)
print_table("Secant", sec_table)
print_table("False Position", fp_table)
print_table("Muller", muller_table)

plt.figure(figsize=(10,6))

plt.plot([row[0] for row in nr_table], [row[1] for row in nr_table], 'o-', label="Newton-Raphson")
plt.plot([row[0] for row in sec_table], [row[1] for row in sec_table], 's-', label="Secant")
plt.plot([row[0] for row in fp_table], [row[1] for row in fp_table], '^-', label="False Position")
plt.plot([row[0] for row in muller_table], [row[1] for row in muller_table], 'd-', label="Muller")

plt.axhline(np.sqrt(2), color='k', linestyle='--', label="True Root √2")
plt.xlabel("Iteration")
plt.ylabel("x value")
plt.title("Convergence of Methods for f(x) = x^2 - 2")
plt.legend()
plt.grid(True)
plt.show()
