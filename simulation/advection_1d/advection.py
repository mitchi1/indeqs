import numpy as np


class LinearAdvection1D:
    # Matrix for LA1D
    A = 0

    # Initialization of constants
    def __init__(self, c, x0, xN, N, deltaT, T):
        self.c = c
        self.x0 = x0
        self.xN = xN
        self.N = N
        self.deltaT = deltaT
        self.T = T

    # CFL (Courant–Friedrichs–Lewy condition) number funct.
    def CFL(self):
        deltaX = (self.xN - self.x0) / self.N
        return np.abs(self.c * self.deltaT / deltaX)

    # check CFL number <=1 or not.
    def checkCFL(self):
        if self.CFL() <= 1:
            flag = True
        else:
            flag = False
        return flag

    # Matrix assembly of LA1D
    def upwindMatrixAssembly(self):
        alpha_min = min(self.CFL(), 0)
        alpha_max = max(self.CFL(), 0)
        a1 = [alpha_max] * (self.N - 1)
        a2 = [1 + alpha_min - alpha_max] * (self.N)
        a3 = [-alpha_min] * (self.N - 1)
        self.A = np.diag(a1, -1) + np.diag(a2, 0) + np.diag(a3, 1)
        self.A[0, -1] = alpha_max
        self.A[N - 1, 0] = -alpha_min

    # Solve u=Au0
    def Solve(self, u0):
        return np.matmul(self.A, u0)

    def LaxWendroffMatrixAssembly(self):
        C = self.CFL()
        aleft = C * (1 + C) / 2.0
        amid = 1.0 - (C * C)
        aright = C * (C - 1) / 2.0
        a1 = [aleft] * (self.N - 1)
        a2 = [amid] * (self.N)
        a3 = [aright] * (self.N - 1)
        self.A = np.diag(a1, -1) + np.diag(a2, 0) + np.diag(a3, 1)
        self.A[0, -1] = aleft
        self.A[self.N - 1, 0] = aright

    def shift_step(self, u0):
        # calculating solution if CFL<=1
        if self.checkCFL() is True:
            print("CFL number is: ", self.CFL())
            self.LaxWendroffMatrixAssembly()
            u = self.Solve(u0)
            return u

        else:
            print("CFL number is greater than 1. CFL: ", self.CFL())


def run_1d_advection(N, x0, xN, deltaT, c, T, LA1D, u0):

    # calculating solution if CFL<=1
    if LA1D.checkCFL() is True:
        print("CFL number is: ", LA1D.CFL())
        LA1D.LaxWendroffMatrixAssembly()
        u0_temp = u0
        u_list = []
        u_list.append(u0)
        for t in range(0, int(LA1D.T / LA1D.deltaT)):
            u = LA1D.Solve(u0_temp)
            u0_temp = u
            u_list.append(u0_temp)
    else:
        print("CFL number is greater than 1. CFL: ", LA1D.CFL())

    return u_list, u


def generate_random_gaussian_initials(size: int, LA1D, key):

    x = np.linspace(LA1D.x0, LA1D.xN, LA1D.N)
    X = np.tile(x, reps=[size, 1])
    a_i = np.repeat(
        np.random.randint(low=0, high=10, size=[size, 1]).T, repeats=LA1D.N, axis=0
    ).T
    mu_i = np.repeat(
        np.random.uniform(low=0, high=4, size=[size, 1]).T, repeats=LA1D.N, axis=0
    ).T
    U_0 = a_i * np.exp(-1 * np.power((X - mu_i) / 2, 2)) * 1 / np.sqrt(2 * np.pi)
    return U_0, a_i, mu_i, X


def simulate_1d_advection_data(LA1D, theta_key, size):

    U_0 = generate_random_gaussian_initials(size, LA1D, key=theta_key)[0]
    U_list = []
    for i in range(U_0.shape[0]):
        # calculating solution if CFL<=1
        if LA1D.checkCFL() is True:
            # print("CFL number is: ", LA1D.CFL())
            LA1D.LaxWendroffMatrixAssembly()
            u0_temp = U_0[i]
            u_list = []
            u_list.append(u0_temp)
            for t in range(0, int(LA1D.T / LA1D.deltaT)):
                u = LA1D.Solve(u0_temp)
                u0_temp = u
                u_list.append(u0_temp)
        else:
            print("CFL number is greater than 1. CFL: ", LA1D.CFL())
        U_list.append(np.array(u_list))
    return np.array(U_list)


def get_measurements_at_point(U, LA1D, x_position):
    x = np.linspace(LA1D.x0, LA1D.xN, LA1D.N)
    # get measurement at position nearest to x_position:
    index = np.argmin(abs(x - x_position))
    return U[:, :, index]


def generate_random_gaussian_initials_fixed(size: int, LA1D, key):

    x = np.linspace(LA1D.x0, LA1D.xN, LA1D.N)
    X = np.tile(x, reps=[size, 1])
    a_i = np.repeat(np.array(5.5).reshape([size, 1]).T, repeats=LA1D.N, axis=0).T
    mu_i = np.repeat(np.array(2).reshape([size, 1]).T, repeats=LA1D.N, axis=0).T
    U_0 = a_i * np.exp(-1 * np.power((X - mu_i) / 2, 2)) * 1 / np.sqrt(2 * np.pi)
    return U_0, a_i, mu_i, X


def simulate_1d_advection_data_fixed(LA1D, theta_key, size):

    U_0 = generate_random_gaussian_initials_fixed(size, LA1D, key=theta_key)[0]
    U_list = []
    for i in range(U_0.shape[0]):
        # calculating solution if CFL<=1
        if LA1D.checkCFL() is True:
            # print("CFL number is: ", LA1D.CFL())
            LA1D.LaxWendroffMatrixAssembly()
            u0_temp = U_0[i]
            u_list = []
            u_list.append(u0_temp)
            for t in range(0, int(LA1D.T / LA1D.deltaT)):
                u = LA1D.Solve(u0_temp)
                u0_temp = u
                u_list.append(u0_temp)
        else:
            print("CFL number is greater than 1. CFL: ", LA1D.CFL())
        U_list.append(np.array(u_list))
    return np.array(U_list)
