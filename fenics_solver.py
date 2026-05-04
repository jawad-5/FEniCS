import sys
from dolfin import *
from mshr import *
import matplotlib.pyplot as plt
set_log_level(30)
# -----------------------------
# Read cylinder radius
# -----------------------------
radius = float(sys.argv[1])

# viscosity
nu = Constant(0.01)

# -----------------------------
# Geometry and mesh
# -----------------------------
channel = Rectangle(Point(0, 0), Point(2.2, 0.41))
cylinder = Circle(Point(0.2, 0.2), radius)
domain = channel - cylinder

mesh = generate_mesh(domain, 48)

# -----------------------------
# Function spaces (Taylor–Hood)
# -----------------------------
V = VectorFunctionSpace(mesh, "P", 2)
Q = FunctionSpace(mesh, "P", 1)

W = FunctionSpace(mesh, V.ufl_element() * Q.ufl_element())

# -----------------------------
# Unknowns and test functions
# -----------------------------
w = Function(W)
(u, p) = split(w)

(v, q) = TestFunctions(W)

# -----------------------------
# Boundary conditions
# -----------------------------
inflow_profile = Expression(
    ("4.0*1.5*x[1]*(0.41-x[1])/(0.41*0.41)", "0.0"),
    degree=2
)

def inflow(x, on_boundary):
    return on_boundary and near(x[0], 0)

def walls(x, on_boundary):
    return on_boundary and (near(x[1], 0) or near(x[1], 0.41))

def obstacle(x, on_boundary):
    return on_boundary and (x[0]-0.2)**2 + (x[1]-0.2)**2 < radius**2 + DOLFIN_EPS

bc_inflow = DirichletBC(W.sub(0), inflow_profile, inflow)
bc_walls = DirichletBC(W.sub(0), Constant((0, 0)), walls)
bc_obstacle = DirichletBC(W.sub(0), Constant((0, 0)), obstacle)

bcs = [bc_inflow, bc_walls, bc_obstacle]

# -----------------------------
# Variational formulation
# -----------------------------
F = (
    nu*inner(grad(u), grad(v))
    + inner(dot(u, nabla_grad(u)), v)
    - div(v)*p
    + q*div(u)
)*dx

# Jacobian
J = derivative(F, w)

# -----------------------------
# Nonlinear solver
# -----------------------------
problem = NonlinearVariationalProblem(F, w, bcs, J)
solver = NonlinearVariationalSolver(problem)

solver.solve()

# -----------------------------
# Split solution
# -----------------------------
(u_sol, p_sol) = w.split()
plt.figure()
c=plot(u_sol)
plt.title("Velocity Field")
plt.colorbar(c)
plt.savefig("velocityy.png",dpi=300)
plt.close()
plt.figure()
c=plot(p_sol)
plt.title("Pressure Field")
plt.colorbar(c)
plt.savefig("pressuree.png",dpi=300)
plt.close()

# -----------------------------
# Mark cylinder boundary
# -----------------------------
boundaries = MeshFunction("size_t", mesh, mesh.topology().dim()-1, 0)

class CylinderBoundary(SubDomain):
    def inside(self, x, on_boundary):
        return on_boundary and (x[0]-0.2)**2 + (x[1]-0.2)**2 < radius**2 + DOLFIN_EPS

CylinderBoundary().mark(boundaries, 1)

ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

# -----------------------------
# Drag computation
# -----------------------------
n = FacetNormal(mesh)

sigma = -p_sol*Identity(2) + 2*nu*sym(grad(u_sol))

drag = -assemble(dot(dot(sigma, n), Constant((1, 0))) * ds(1))

# -----------------------------
# Output drag value
# -----------------------------
print(float(drag))