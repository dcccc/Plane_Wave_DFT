import numpy as np
import scipy
from scipy import linalg
from scipy import special

from wavefunction_density import *
from cal_E import *
# from potential import *
from hamiltionian import *
from rvv10 import rvv10_nl
try:
    import pylibxc
    libxc_installed = True
except:
    print("pylibxc is not installed!")
    libxc_installed = False


# 计算能量


def cal_hf_energy(psi_g_3d, op_coul, g2vector_mask):

    psi_r = [np.fft.ifftn(i) for i in psi_g_3d]
    grid = g2vector_mask.shape
    e_hf = 0.0
    for i in range(len(psi_g_3d)):
        for a in range(len(psi_g_3d)):
            phi_ia = np.fft.fftn(np.conj(psi_r[i])*psi_r[a])[g2vector_mask] 
            e_hf += np.sum(phi_ia*np.conj(phi_ia)*op_coul)

    e_hf = np.prod(grid)**2*e_hf *-2
    return(e_hf.real)


#计算动能

def cal_kinetic_e(psi_g, g2_vector, state_occupy_list ):
    
    E_kinectic = 0.0
    for i,occupy  in enumerate(state_occupy_list):
    
        E_kinectic = E_kinectic + np.sum(np.conj(psi_g[i]) * g2_vector * psi_g[i] ).real * occupy
    
    return(E_kinectic)

# xalpha XC能

def cal_E_xc(rho_value, vol, state_occupy_list , n_point, g1_vector, libxc=[],
             rvv10_para = [0,0]):
    rho_r, rho_grad_r, kden, rho_lapl = rho_value
    is_need_tau = np.sum([xc.get_flags() & pylibxc.flags.XC_FLAGS_NEEDS_TAU  for xc in libxc]) 
    is_need_lap = np.sum([xc.get_flags() & pylibxc.flags.XC_FLAGS_NEEDS_LAPLACIAN  for xc in libxc]) 
    is_gga  = np.sum([xc.get_family() & pylibxc.flags.XC_FAMILY_GGA  for xc in libxc])
    is_gga += np.sum([xc.get_family() & pylibxc.flags.XC_FAMILY_HYB_GGA for xc in libxc]) 
    is_gga = is_gga > 0
    
    E_xc = 0.0
    shape = rho_r.shape
    inp = {}
    if libxc != [] and libxc_installed:
        inp["rho"] = np.ascontiguousarray(rho_r.reshape((-1,)))
        if is_gga or is_need_lap or is_need_tau :
            rho_grad_r_x , rho_grad_r_y , rho_grad_r_z = rho_grad_r 
            rho_grad_r_total = rho_grad_r_x**2 + rho_grad_r_y**2 + rho_grad_r_z**2
            # print("rho_grad_r", rho_grad_r_total[:,0,0])
            inp["sigma"] = np.ascontiguousarray(rho_grad_r_total.reshape((-1,)))

        if is_need_tau:
           inp["tau"] = np.ascontiguousarray(kden.reshape((-1,)))

        if is_need_lap:
            inp["lapl"] = np.ascontiguousarray(rho_lapl.reshape((-1,)))

        for xc in libxc:   
            res = xc.compute(inp, do_exc=True, do_vxc=False)
            E_xc += np.sum(res['zk'].reshape(shape) * rho_r)* vol / n_point 
    else:
        alpha = 2. / 3.
        E_xc = -9./8.* alpha * np.cbrt(3./ np.pi) * np.sum( rho_r**(4./3.))    
        E_xc = E_xc * vol / n_point * 0.5


    b_value, c_value = rvv10_para
    E_rvv10 = 0. 
    if b_value > 0 and c_value>0:
        E_rvv10, V_rvv10= rvv10_nl(rho_r, rho_grad_r, g1_vector, vol, is_potential=False,
                                   b_value=b_value, c_value=c_value)


    return(E_xc, E_rvv10)

# 计算Hatree势能

def cal_E_hatree(rho_r, g2_vector, g_vector_mask, vol, n_point, grid_point):
 
    rho_g = np.conj(np.fft.fftn(rho_r)  / n_point) 
   
    V_hatree_r = cal_V_hatree(rho_r.copy(), g2_vector.copy(), grid_point )
    V_hatree_g = np.fft.fftn(V_hatree_r)
    
    E_hatree =  np.sum(rho_g[g_vector_mask][1:] * V_hatree_g[g_vector_mask][1:] ).real
   
    E_hatree = E_hatree * vol / n_point / 2.
    
    return(E_hatree)

# 局域能

def cal_E_loc(V_loc_r, rho_r, g2_vector, g_vector_mask, vol, grid_point ):
    
    n_point = np.prod(grid_point)
    
    V_loc_g = np.fft.fftn(V_loc_r)
    rho_g = np.conj(np.fft.fftn(rho_r)  / n_point) 
    
    E_loc_g = np.sum(V_loc_g[g_vector_mask][1:] * rho_g[g_vector_mask][1:]).real
    
    E_loc_g =  E_loc_g * vol / n_point
    
    return(E_loc_g)

# ps core能量

def cal_pspcore_E(atom_symbol, atom_charge, ps_list, vol):
    
    
    atom_core = {}
    
    for ps in ps_list.values():
        c1,c2,c3,c4 = ps.c_loc
        r_loc = ps.r_loc
        zval  = ps.zval
        
        tmp_v = 2. * np.pi * zval * r_loc**2 + (2.* np.pi)**1.5 * r_loc**3 * \
                                               (c1 + 3.* c2 + 15. * c3 + 105. * c4)
        atom_core[ps.atom_specie] = tmp_v
    
    
    tot_charge = np.sum(atom_charge)
    E_pspcore  = 0.0
    
    for n, i in enumerate(atom_symbol):
        E_pspcore = E_pspcore + atom_core[i]
    
    E_pspcore = tot_charge * E_pspcore / vol
    
    return(E_pspcore)

# ps非局域能

def cal_E_ps_nloc(beta_nl, psi_g, ps_list, atom_symbol, state_occupy_list):
    
    e_Ps_nloc = 0.
    for n, occupy in enumerate(state_occupy_list):
        psi = psi_g[n]
        for i in range(len(atom_symbol)):  # 每个原子
            ps = ps_list[atom_symbol[i]]
            for l in range(0, ps.l_max):  #每个层            
                for m in range(-l , l+1):            # 每个伸展方向
                    tmp_beta_psi = np.zeros(ps.n_proj[l], dtype = np.complex128)
                    for iprj in range(0, ps.n_proj[l] ):
                        tmp_beta_psi[iprj] = np.sum(np.conj(beta_nl[i][l][m+l][iprj]) * psi)
                    
                    
                    for iprj in range(0, ps.n_proj[l] ): # 每个投影算符   
                        for jprj in range(0, ps.n_proj[l]): # 每个投影算符
                            e_Ps_nloc = e_Ps_nloc + ps.ps_proj[l][iprj, jprj] * \
                                                    np.real(np.conj(tmp_beta_psi[iprj]) * tmp_beta_psi[jprj]) *\
                                                    occupy
    e_Ps_nloc = e_Ps_nloc * 2.  
                        
    return(e_Ps_nloc)


# ewald 能


def cal_ewald_sum(atom_pos, latt9, rec_latt, atom_charge):
    
    vol = np.linalg.det(latt9)
    
    rec_lat = np.linalg.inv(latt9).T * 2. * np.pi
    
    len_latt    = np.linalg.norm(latt9, axis = 1)
    len_reclatt = np.linalg.norm(rec_lat, axis = 1)
    
    atom_num = len(atom_pos)
    
    g_cut = 2.
    e_cut = 1.e-8
    
    yita  = (g_cut**2 / np.log(e_cut) * -1.)**0.5 / 2.
    

    
    # 自相互作用能
    e_self = -2. * yita * np.sum(atom_charge**2) / np.pi**0.5  \
             - np.pi * np.sum(atom_charge)**2 / (vol * yita**2)
    

    # 实空间部分
    
    e_real = 0.0
    
    tmax = (0.5 * np.log(e_cut) * -1.)**0.5 / yita
    
    n1 = int(np.around(tmax / len_latt[0] + 1.5 ))
    n2 = int(np.around(tmax / len_latt[1] + 1.5 ))
    n3 = int(np.around(tmax / len_latt[2] + 1.5 ))
    
    
    
    for i in range(atom_num):
        for j in range(atom_num):
            qij = atom_charge[i] * atom_charge[j]
            
            posij = atom_pos[i] - atom_pos[j]
            for ii in range(-n1,n1+1):
                for jj in range(-n2,n2+1):
                    for kk in range(-n3,n3+1):
                        if i != j or abs(ii) + abs(jj) + abs(kk) != 0:
                            t1 = ii*latt9[0] + jj*latt9[1] + kk*latt9[2]
                            rmag2 = np.linalg.norm(t1 - posij)
                            e_real =  e_real + qij * special.erfc(rmag2 * yita ) / rmag2
                            
                            
    # 倒空间部分
    
    e_rec = 0.0 
    
    m1 = int(np.around(g_cut / len_reclatt[0] + 1.5 ))
    m2 = int(np.around(g_cut / len_reclatt[1] + 1.5 ))
    m3 = int(np.around(g_cut / len_reclatt[2] + 1.5 ))
    
    
    for ii in range(-m1,m1+1):
        for jj in range(-m2,m2+1):
            for kk in range(-m3,m3+1):
                if abs(ii) + abs(jj) + abs(kk) != 0:
                    g  = ii * rec_latt[0]  + jj * rec_latt[1] + kk * rec_latt[2]                
                    g2 =  np.sum(g * g)
                    x  = 4. * np.pi / vol * np.exp(-0.25 * g2 / yita**2 ) / g2
                    
                    for i in range(atom_num):
                        for j in range(atom_num):
                            qij = atom_charge[i] * atom_charge[j]
                            posij = atom_pos[i] - atom_pos[j]
                            gtau  = np.sum(g * posij)
                            
                            e_rec = e_rec + x * qij * np.cos(gtau)
                            
    e_wald = (e_self + e_real + e_rec ) * 0.5 
    
    
    return(e_wald)

# 总能

def cal_E_total(psi_g_3d, V_loc_r, rho_value, beta_nl, input, g_vector, libxc, exx_alpha=0.0, 
                exx_lr = 0., rvv10_para=[0.,0.] ):
    
	
    state_occupy_list = input.state_occupy_list
    grid_point    = input.grid_point
    atom_pos      = input.coord
    atom_num      = len(input.coord)
    atom_symbol   = input.atom_symbol
    vol           = input.vol
    atom_charge   = input.atom_charge
    atom_pos      = input.coord
    latt9         = input.latt9
    rec_latt      = input.rec_latt 
    ps_list       = input.ps_list
	
    gx_vector_mask = g_vector.gx_vector_mask
    g1_vector      = g_vector.g1_vector
    g2_vector      = g_vector.g2_vector
    n_gxw          = g_vector.n_gxw
    g_vector_mask  = g_vector.g_vector_mask
    op_coul        = g_vector.op_coul
    op_coul_lr     = g_vector.op_coul_lr
	
    n_point    = np.prod(grid_point)
    
    rho_r      = cal_rhoe(psi_g_3d,  vol, state_occupy_list, grid_point)

    E_hf = 0.0 
    if exx_alpha > 0.0:
        E_hf  = cal_hf_energy(psi_g_3d, op_coul[g_vector_mask] ,   g_vector_mask) / vol /2 * exx_alpha
    if exx_lr    != 0.0:
        E_hf += cal_hf_energy(psi_g_3d, op_coul_lr[g_vector_mask] , g_vector_mask) / vol /2 * exx_lr

    E_kinectic = cal_kinetic_e(psi_g_3d, g2_vector, state_occupy_list )

    E_xc = 0.0
    E_rvv10 = 0.0
    if exx_alpha != 1.0:
        E_xc, E_rvv10 = cal_E_xc(rho_value, vol, state_occupy_list , n_point, g1_vector, 
                                 libxc=libxc, rvv10_para=rvv10_para)
    
    E_hatree   = cal_E_hatree(rho_r, g2_vector, g_vector_mask.copy(), vol, n_point, grid_point)    
    
    E_loc      = cal_E_loc(V_loc_r, rho_r, g2_vector, g_vector_mask, vol, n_point )
    
    E_ps_nl    = cal_E_ps_nloc(beta_nl, psi_g_3d, ps_list, atom_symbol, state_occupy_list) 
    
    E_pscore   = cal_pspcore_E(atom_symbol, atom_charge, ps_list, vol)
    
    E_NN       = cal_ewald_sum(atom_pos, latt9, rec_latt, atom_charge) 
    
    E_total    = [E_kinectic, E_xc, E_hf, E_hatree, E_loc, E_ps_nl, E_pscore, E_NN, E_rvv10] 
    
    
    
    
    return(E_total)
