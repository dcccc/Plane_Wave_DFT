# This code is trnaslated from the rvv10 functional fortran code in quantum espresso 
# https://gitlab.com/QEF/q-e/-/blob/develop/Modules/xc_rVV10.f90

import numpy as np
import copy, os

epsr      = 1.e-12
epsg      = 1.e-10
Nr_points = 1024
r_max     = 100.0
dr        = r_max/Nr_points
dk        = 2.0*np.pi/r_max
q_min     = 1.0e-4
q_cut     = 0.5
Nqs       = 20
q_mesh    = [q_min, 3.0e-4, 5.893850845618885e-4, 1.008103720396345e-3, \
            1.613958359589310e-3, 2.490584839564653e-3, 3.758997979748929e-3, 5.594297198907115e-3,\
            8.249838297569416e-3, 1.209220822453922e-2, 1.765183095571029e-2, 2.569619042667097e-2, \
            3.733577865542191e-2, 5.417739477463518e-2, 7.854595729872216e-2, 0.113805449932145e0,  \
            0.164823306218807e0 , 0.238642339497217e0 , 0.345452975434964e0 , q_cut ]

q_mesh    = np.array(q_mesh)
b_value = 6.3
c_value = 0.0093


beta = 0.0625 * (3.0 / (b_value**2) )**(0.75)


xc_rvv10_para = {
    "MGGA_C_R2SCAN,MGGA_X_R2SCAN":[11.95, 0.0093], # Phys. Rev. B 106, 075422
    "GGA_C_PBE,GGA_X_PBE":        [6.3,   0.0093], # PHYSICAL REVIEW B 87, 041108(R) (2013)
    "MGGA_C_SCAN,MGGA_X_SCAN":    [15.7,  0.0093], # Phys. Rev. X 6, 041005
    "LDA_C_XALPHA,GGA_X_RPW86":   [15.7,  0.0093], # PHYSICAL REVIEW B 87, 041108(R) (2013)
    "MGGA_XC_B97M_V":             [6.0,   0.0093], #J. Phys. Chem. Lett. (2017) 8 (1): 35–40.
    "HYB_MGGA_XC_WB97M_V":        [6.2,   0.0093], #J. Phys. Chem. Lett. (2017) 8 (1): 35–40.
    "HYB_GGA_XC_WB97X_V":         [6.2,   0.0093], #J. Phys. Chem. Lett. (2017) 8 (1): 35–40.
} 



def radial_fft( phi ):

    phi_k = np.zeros(Nr_points+1, dtype=np.float64)

    for ri in range(1,Nr_points+1):
        r = ri * dr
        phi_k[0] += phi[ri]*r**2
    
    phi_k[0] = phi_k[0] - 0.5*(Nr_points*dr)**2*phi[Nr_points]


    for ki in range(1,Nr_points+1):
        k = ki * dk
        for ri in range(1,Nr_points+1):
            r = ri * dr
            phi_k[ki] = phi_k[ki] +  phi[ri]*r*np.sin(k*r)/k
        
        phi_k[ki] = phi_k[ki] - 0.5*phi[Nr_points]*r*np.sin(k*r)/k

    phi = phi_k * 4.0 * np.pi * dr

    return(phi)

def spline(phi):

    temp = np.zeros(Nr_points+1, dtype=np.float64)
    d2   = np.zeros(Nr_points+1, dtype=np.float64)

    for ri in range(1,Nr_points):
        tmp1 = 0.5
        tmp2 = tmp1*d2[ri-1] + 2.0
        d2[ri] = (tmp1 - 1.0)/tmp2

        temp[ri] = (phi[ri+1] - phi[ri])/dk - (phi[ri] - phi[ri-1])/dk
        temp[ri] = (6.0*temp[ri]/dk/2 - tmp1*temp[ri-1])/tmp2


    d2[Nr_points] = 0.0
    for ri in range(Nr_points-1, -1,-1):
        d2[ri] = d2[ri]*d2[ri+1] + temp[ri]
    
    return(d2)

def generate_kernel(q_mesh, Nr_points, Nqs):

    kernel    = np.zeros((Nqs, Nqs, Nr_points+1), dtype=np.float64)
    d2phi_dk2 = np.zeros((Nqs, Nqs, Nr_points+1), dtype=np.float64)
    tmp0      = np.zeros(Nr_points+1)
    for qi in range(Nqs):
        for qj in range(qi+1):
            for ri in range(1,Nr_points+1):
                # eq(5) in PHYSICAL REVIEW B 87, 041108(R) (2013)
                d1 = q_mesh[qi] * (dr*ri)**2
                d2 = q_mesh[qj] * (dr*ri)**2
                tmp0[ri] = -24/((d1+1)*(d2+1)*(d1+d2+2.0))
            tmp = radial_fft(tmp0 )

            
            kernel[qi, qj, :] =  tmp
            kernel[qj, qi, :] =  tmp
            d2phi_dk2[qi, qj] = spline( kernel[qi, qj])
            d2phi_dk2[qj, qi] = d2phi_dk2[qi, qj]

    
    return(kernel, d2phi_dk2)

def get_q0(rho, grho, grid, b_value=6.3, c_value=0.0093):

    q0        = np.ones(grid, dtype=np.float64)*q_cut
    dq0_drho  = np.zeros(grid, dtype=np.float64)
    dq0_dgrho = np.zeros(grid, dtype=np.float64)
    
    m_cut = 12

    for i in range(grid[0]):
        for j in range(grid[1]):
            for k in range(grid[2]):
                n  = rho[i, j, k]
                grho_2 = np.sum(grho[:,i, j, k]**2)
                grho_ = np.sqrt(grho_2)
                wp2 = 16.*np.pi*n
                wg2 = 4.*c_value*(grho_/n)**4

                k_ = 3.0*b_value * np.pi * (n/(9.0*np.pi))**(1.0/6)
                w0 = np.sqrt(wg2+wp2/3.0)

                q = w0 / k_

                exponent = 0.
                dq0_dq   = 0.
                for idx in range(1, m_cut+1):
                    exponent += (q/q_cut)**idx /idx
                    dq0_dq   += (q/q_cut)**(idx-1)
   
                q0[i,j,k] = q_cut * (1.0-np.exp(-exponent))
                dq0_dq   *= np.exp(-exponent)

                
                if q0[i,j,k] < q_min:
                     q0[i,j,k] = q_min
                
                dw0_dn = 1./(2.*w0) * (16./3.0*np.pi-4.0*wg2/n)
                dk_dn = k_ / (6.0*n)
                
                dq0_drho[i,j,k] = dq0_dq / k_**2 *(dw0_dn * k_ - dk_dn*w0)
                
                if grho_2 > epsr:
                    dq0_dgrho[i,j,k] = dq0_dq / (2.0*k_*w0) * 4.0*wg2 / grho_2
                else:
                    dq0_dgrho[i,j,k] = 0.0

    return(q0, dq0_drho, dq0_dgrho)

# the vectorized verison
def get_q0_2(rho, grho, grid, b_value=6.3, c_value=0.0093):

    q0        = np.ones(grid, dtype=np.float64)*q_cut
    dq0_drho  = np.zeros(grid, dtype=np.float64)
    dq0_dgrho = np.zeros(grid, dtype=np.float64)
    
    m_cut = 12

    
    grho_2 = np.sum(grho**2, axis=0)
    grho_  = np.sqrt(grho_2)
    wp2 = 16.*np.pi*rho
    wg2 = 4.*c_value*(grho_/rho)**4
    
    k_ = 3.0*b_value * np.pi * (rho/(9.0*np.pi))**(1.0/6)
    w0 = np.sqrt(wg2+wp2/3.0)

    q = w0 / k_

    exponent = np.zeros(grid, dtype=np.float64)
    dq0_dq   = np.zeros(grid, dtype=np.float64)
    for idx in range(1, m_cut+1):
        exponent += (q/q_cut)**idx/idx
        dq0_dq   += (q/q_cut)**(idx-1)
   
    q0        = q_cut * (1.0-np.exp(-exponent))
    dq0_dq   *= np.exp(-exponent)

                
    mask = q0 < q_min
    q0[mask] = q_min
    
    dw0_dn = 1./(2.*w0) * (16./3.0*np.pi-4.0*wg2/rho)
    dk_dn = k_ / (6.0*rho)
    
    dq0_drho = dq0_dq / k_**2 *(dw0_dn * k_ - dk_dn*w0)
    
    mask = grho_2 > epsr
    dq0_dgrho[mask] = dq0_dq[mask] / (2.0*k_[mask]*w0[mask]) * 4.0*wg2[mask] / grho_2[mask]
    mask = grho_2 <= epsr
    dq0_dgrho[mask] = 0.0
    
    
    return(q0, dq0_drho, dq0_dgrho)

def initialize_spline_interpolation(x):

    Nx   = len(x)
    d2y_dx2 = np.zeros((20, 20), dtype=np.float64)
    y    = np.zeros(Nx, dtype=np.float64)
    temp = np.zeros(Nx, dtype=np.float64)

    for i in range(Nx):
        y[:] = 0.0 
        y[i] = 1.0 
        d2y_dx2[i,0] = 0.0
        temp[0] = 0.0

        for j in range(1, Nx-1):
            tmp1 = (x[j] - x[j-1])/(x[j+1]-x[j-1])
            tmp2 = tmp1*d2y_dx2[i,j-1] + 2.
            d2y_dx2[i,j] = (tmp1 - 1.0)/tmp2
            temp[j] = (y[j+1] - y[j])/(x[j+1]-x[j]) - (y[j] - y[j-1])/(x[j]-x[j-1])
            temp[j] = (6.0*temp[j]/(x[j+1]-x[j-1]) - tmp1*temp[j-1])/tmp2
        
        d2y_dx2[i,Nx-1] = 0.0

        for j in range(Nx-2, -1,-1):
            d2y_dx2[i,j] = d2y_dx2[i,j]*d2y_dx2[i,j+1] + temp[j]

    
    return(d2y_dx2)

d2y_dx2 = initialize_spline_interpolation(q_mesh)


def spline_interpolation(q_mesh, q0, theta):
    
    x, evaluation_points, values = q_mesh, q0, theta
    grid = q0.shape
    Nx = len(q_mesh)
    y = np.zeros(Nx, dtype=np.float64)

    d2y_dx2 = initialize_spline_interpolation(x)

    for i in range(grid[0]):
        for j in range(grid[1]):
            for k in range(grid[2]):
                lower_bound = 0
                upper_bound = Nx-1
                while (upper_bound - lower_bound > 1):
                    mid = (upper_bound + lower_bound) // 2
                    if evaluation_points[i,j,k] > q_mesh[mid]:
                        lower_bound = mid
                    else:
                        upper_bound = mid

                dx = x[upper_bound] - x[lower_bound]
                
                a = (x[upper_bound] - evaluation_points[i,j,k]) / dx
                b = (evaluation_points[i,j,k] - x[lower_bound]) / dx
                c = (a**3 - a) * dx**2 / 6.
                d = (b**3 - b) * dx**2 / 6.

                for ii in range(Nx):
                    y[:] = 0
                    y[ii] = 1
                    values[i,j,k,ii] = a * y[lower_bound] + b * y[upper_bound] + \
                    c * d2y_dx2[ii, lower_bound] + d * d2y_dx2[ii, upper_bound]


    return(values)

# the vectorized verison
def spline_interpolation_2(q_mesh, q0, theta):
    
    x, evaluation_points, values = np.array(q_mesh), q0, theta
    grid = q0.shape
    Nx = len(q_mesh)
    y = np.zeros(Nx, dtype=np.float64)

    d2y_dx2 = initialize_spline_interpolation(x)

   
    lower_bound = np.sum(evaluation_points[...,np.newaxis] > q_mesh, axis=-1)-1
    upper_bound = lower_bound +1
    

    dx = x[upper_bound] - x[lower_bound]
    
    a = (x[upper_bound] - evaluation_points) / dx
    b = (evaluation_points - x[lower_bound]) / dx
    c = (a**3 - a) * dx**2 / 6.
    d = (b**3 - b) * dx**2 / 6.

    for ii in range(Nx):
        y[:] = 0.
        y[ii] = 1
        values[...,ii] = a * y[lower_bound] + b * y[upper_bound] + \
        c * d2y_dx2[ii][lower_bound] + d * d2y_dx2[ii][upper_bound]


    return(values)

def get_theta(rho, q0, b_value=6.3):

    grid = rho.shape
    theta = np.zeros(list(grid)+[Nqs], dtype=np.complex128)

    theta = spline_interpolation(q_mesh, q0, theta)

    for i in range(grid[0]):
        for j in range(grid[1]):
            for k in range(grid[2]):
                theta[i,j,k] = theta[i,j,k] * 1.0/(3.0 * np.sqrt(np.pi)*b_value**(3./2.)) * \
                               (rho[i,j,k]/np.pi)**(3./4.)

    
    theta[rho < epsr ] = 0.0

    for i in range(theta.shape[-1]):
        theta[:,:,:,i] = np.fft.ifftn(theta[:,:,:,i])

    return(theta)

# the vectorized verison
def get_theta_2(rho, q0, b_value=6.3):

    grid = rho.shape
    theta = np.zeros(list(grid)+[Nqs], dtype=np.complex128)

    theta = spline_interpolation_2(q_mesh, q0, theta)

    theta = theta * 1.0/(3.0 * np.sqrt(np.pi)*b_value**(3./2.)) * \
                    (rho[...,np.newaxis]/np.pi)**(3./4.)
    
    theta[rho < epsr ] = 0.0
    for i in range(theta.shape[-1]):
        theta[:,:,:,i] = np.fft.ifftn(theta[:,:,:,i])

    return(theta)

def interpolate_kernel(k, kernel, d2phi_dk2):

    kernel_k = np.zeros((Nqs, Nqs), dtype=np.float64)
    ki = int(k/dk)

    if k%dk == 0.:
        for i in range(Nqs):
            for j in range(i, Nqs):
                kernel_k[i,j] = kernel[i,j,ki]
                kernel_k[j,i] = kernel[j,i,ki]
    else:
        a = (dk*(ki+1) - k)/dk
        b = (k - dk*ki)/dk
        c = (a**3 - a)*dk**2/6.
        d = (b**3 - b)*dk**2/6.

        for i in range(Nqs):
            for j in range(i+1):
                kernel_k[i,j] = a*kernel[i,j,ki] + b*kernel[i,j,ki+1] + \
                                c*d2phi_dk2[i,j,ki] + d*d2phi_dk2[i,j,ki+1]
                kernel_k[j,i] = kernel_k[i,j]
    
    return(kernel_k)

# the vectorized verison
def interpolate_kernel_2(k, kernel, d2phi_dk2):

    kernel_k = np.zeros(list(k.shape)+[Nqs, Nqs], dtype=np.float64)
    ki = np.int32(k/dk)
    
    tmp_kernel = kernel.transpose(2, 0, 1)
    tmp_d2phi_dk2  = d2phi_dk2.transpose(2, 0, 1)
    
    mask = k%dk == 0.
    tmp_kernel[ki]
    kernel_k[mask] = tmp_kernel[ki[mask]]
    
    mask = k%dk != 0.
    a = (dk*(ki[mask]+1) - k[mask])/dk
    b = (k[mask] - dk*ki[mask])/dk
    c = (a**3 - a)*dk**2/6.
    d = (b**3 - b)*dk**2/6.

    kernel_k[mask] = np.einsum("i,ijk->ijk", a,tmp_kernel[ki[mask]],      optimize=True) + \
                     np.einsum("i,ijk->ijk", b,tmp_kernel[ki[mask]+1],    optimize=True) + \
                     np.einsum("i,ijk->ijk", c,tmp_d2phi_dk2[ki[mask]],   optimize=True) + \
                     np.einsum("i,ijk->ijk", d,tmp_d2phi_dk2[ki[mask]+1], optimize=True)
    
    return(kernel_k)


def get_vdw_energy(theta, rho, q0, kernel, d2phi_dk2, g1vector, cell_volume):

    kernel_k = np.zeros((Nqs, Nqs),  dtype=np.float64)
    u_vdw    = np.zeros(theta.shape, dtype=np.complex128)

    vdw_energy    = 0.
    grid = rho.shape
    for i in range(grid[0]):
        for j in range(grid[1]):
            for k in range(grid[2]):
                g = np.sum(g1vector[i,j,k]**2)**0.5
                if g > 0 or i+j+k==0:                    
                    kernel_k = interpolate_kernel(g, kernel, d2phi_dk2)
                    for ii in range(Nqs):
                        for jj in range(Nqs):
                            u_vdw[i,j,k,ii]+= kernel_k[ii,jj] * theta[i,j,k,jj] 

                        vdw_energy += u_vdw[i,j,k,ii] * np.conj(theta[i,j,k,ii]) 




    vdw_energy = cell_volume * vdw_energy / 2

    return(vdw_energy, u_vdw)

# the vectorized verison
def get_vdw_energy_2(theta, rho, q0, kernel, d2phi_dk2, g1vector, cell_volume):
    
    grid = rho.shape
    kernel_k = np.zeros([grid[1], grid[2], Nqs, Nqs],  dtype=np.float64)
    u_vdw    = np.zeros(theta.shape, dtype=np.complex128)

    vdw_energy    = 0.
    grid = rho.shape
    g = np.sum(g1vector**2, axis=-1)**0.5
    for i in range(grid[0]):
  
        tmp_g = g[i]
        mask = tmp_g > 0
        if i==0:
            mask[0,0] = True
        
        kernel_k[:] = 0.
        kernel_k[mask] = interpolate_kernel_2(tmp_g[mask], kernel, d2phi_dk2)
        
        u_vdw[i] = np.einsum("jknm,jkm->jkn", kernel_k, theta[i], optimize=True)

        vdw_energy += np.einsum("jkm,jkm->", u_vdw[i], np.conj(theta[i]), optimize=True)


    vdw_energy = cell_volume * vdw_energy / 2

    return(vdw_energy.real, u_vdw)

def get_potential(q0, dq0_drho, dq0_dgrho, rho, grho, u_vdW, b_value=6.3):
    
    grid = rho.shape
    h_prefactor = np.zeros(grid)
    potential   = np.zeros(grid)
    h           = np.zeros(grid, dtype=np.complex128)
    
    const = 1.0 / (3.0 * b_value**(3.0/2.0) * np.pi**(5.0/4.0))
    # d2y_dx2 = initialize_spline_interpolation(q_mesh)
    y = np.zeros(Nqs)
    
    
    for i in range(grid[0]):
        for j in range(grid[1]):
            for k in range(grid[2]):
                q_low = 0
                q_hi = 19 
                while(q_hi-q_low>1):
                    q = int((q_hi + q_low)/2)
                    if q_mesh[q] > q0[i,j,k]:
                        q_hi=q
                    else:
                        q_low=q
                
                dq = q_mesh[q_hi] - q_mesh[q_low]
                
                a = (q_mesh[q_hi] - q0[i,j,k])/dq
                b = (q0[i,j,k] - q_mesh[q_low])/dq
                c = (a**3 - a)*dq**2/6.0
                d = (b**3 - b)*dq**2/6.0
                e = (3.0*a**2 - 1.0)*dq/6.0
                f = (3.0*b**2 - 1.0)*dq/6.0
                
                for pi in range(Nqs):
                    y[:] = 0
                    y[pi] = 1.0
                    
                    dP_dq0 = (y[q_hi] - y[q_low])/dq - e*d2y_dx2[pi,q_low] + f*d2y_dx2[pi,q_hi]
                    P = a*y[q_low] + b*y[q_hi] + c*d2y_dx2[pi,q_low] + d*d2y_dx2[pi,q_hi]
                    
                    rho_ijk = rho[i,j,k]
                    if (rho_ijk > epsr):
                        
                        dtheta_dn = const * (3.0/4.0) / (rho_ijk**(1.0/4.0))  * P + \
                                    const * rho_ijk**(3.0/4.0) *  dP_dq0 * dq0_drho[i,j,k]
                        dtheta_dgradn = const *rho_ijk**(3.0/4.0) * dP_dq0 * dq0_drho[i,j,k]
  
                        potential[i,j,k] += u_vdW[pi,i,j,k]* dtheta_dn 
    
    
                        if q0[i,j,k] != q_mesh[-1]:
                            h_prefactor[i,j,k] += u_vdW[pi,i,j,k]* dtheta_dgradn
                    
  
                
                
    # print(np.sum(h_prefactor),np.sum(potential))
    for i in range(3):
        h = h_prefactor * grho[i]
        tmp = np.fft.fftn(h)
        h = h *1.0j*g1vector[:,:,:,i]
        h = np.fft.ifftn(h)
        potential = potential - h.real
        
    return(potential)

# the vectorized verison
def get_potential_2(q0, dq0_drho, dq0_dgrho, rho, grho, g1vector, u_vdW, b_value=6.3):
    
    grid = rho.shape
    h_prefactor = np.zeros(grid)
    potential   = np.zeros(grid)
    h           = np.zeros(grid, dtype=np.complex128)
    
    const = 1.0 / (3.0 * b_value**(3.0/2.0) * np.pi**(5.0/4.0))
    # d2y_dx2 = initialize_spline_interpolation(q_mesh.tolist())
    y = np.zeros(Nqs)
    
    q_low = np.sum(q0[...,np.newaxis] > q_mesh, axis=-1)-1
    q_hi  = q_low +1

    dq = q_mesh[q_hi] - q_mesh[q_low]
    
    a = (q_mesh[q_hi] - q0)/dq
    b = (q0 - q_mesh[q_low])/dq
    c = (a**3 - a)*dq**2/6.0
    d = (b**3 - b)*dq**2/6.0
    e = (3.0*a**2 - 1.0)*dq/6.0
    f = (3.0*b**2 - 1.0)*dq/6.0
    
    
    for pi in range(Nqs):
        y[:] = 0
        y[pi] = 1.0
        
        dP_dq0 = (y[q_hi] - y[q_low])/dq - d2y_dx2[pi][q_low]*e + d2y_dx2[pi][q_hi]*f
        P = y[q_low]*a + y[q_hi]*b + d2y_dx2[pi][q_low]*c + d2y_dx2[pi][q_hi]*d
        
        mask = rho > epsr
        dtheta_dn = const * (3.0/4.0) / (rho[mask]**(1.0/4.0))  * P[mask] + \
                    const * rho[mask]**(3.0/4.0) *  dP_dq0[mask] * dq0_drho[mask]
        
        potential[mask] += u_vdW[pi][mask].real* dtheta_dn
    
        mask = np.logical_and(q0 != q_mesh[-1], mask)
        dtheta_dgradn = const *rho[mask]**(3.0/4.0) * dP_dq0[mask] * dq0_drho[mask]
        h_prefactor[mask] +=  u_vdW[pi][mask].real* dtheta_dgradn
  

    for i in range(3):
        h = h_prefactor * grho[i]
        tmp = np.fft.fftn(h)
        h = h *1.0j*g1vector[:,:,:,i]
        h = np.fft.ifftn(h)
        potential = potential - h.real
        
    return(potential)


if os.path.exists("rvv10_kernel.npy"):
    kernel = np.load("rvv10_kernel.npy")
else:
    kernel = generate_kernel(q_mesh, Nr_points, Nqs)
    np.save("rvv10_kernel.npy", kernel)

import time

def rvv10_nl(rho, grho, g1vector, volume,
             is_potential=False, b_value=6.3, c_value=0.0093):

    beta = 0.0625 * (3.0 / (b_value**2) )**(0.75)
    grho_ = np.array(grho)
    grid = rho.shape
    time0 = time.time()
    q0, dq0_drho, dq0_dgrho = get_q0_2(rho, grho_, grid, b_value=b_value, c_value=c_value)
    time_q0 = time.time()

    theta = get_theta_2(rho, q0, b_value=b_value)
    time_theta = time.time()

    vdw_energy, u_vdw = get_vdw_energy_2(theta, rho, q0, kernel[0], kernel[1], 
                                       g1vector, volume)
    time_e = time.time()

    vdw_energy += beta * volume / np.prod(grid) * np.sum(rho)

    potential = None 
    if is_potential:
         u_vdw_g = np.array([np.fft.fftn(u_vdw[:,:,:,i]) for i in range(Nqs)])
         potential = get_potential_2(q0, dq0_drho, dq0_dgrho, rho, grho_, g1vector,
                                     u_vdw_g, b_value=b_value)
        #  print("potential:", np.sum(potential), "u_vdw:", np.sum(u_vdw))
         potential = potential + beta #* volume/np.prod(grid) * rho
    time_v = time.time()

    return(np.real(vdw_energy)/2, potential)
